// SPDX-License-Identifier: MIT
//
// Python bindings. They use Python's buffer protocol, which NumPy, array.array and
// others support, so NumPy is not needed to build or use them.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <cstdint>
#include <exception>
#include <new>
#include <string_view>
#include <utility>
#include <vector>

#include "audiofeat/audiofeat.hpp"

namespace {

using audiofeat::Config;
using audiofeat::Extractor;
using audiofeat::Matrix;

/// Turns the C++ exception being handled into a Python one.
void set_error() {
    try {
        throw;
    } catch (const std::bad_alloc&) {
        PyErr_NoMemory();
    } catch (const std::invalid_argument& e) {
        PyErr_SetString(PyExc_ValueError, e.what());
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
    }
}

// Features: a read-only table that others can use without copying it

struct FeaturesObject {
    PyObject_HEAD
    Matrix* matrix;
    Py_ssize_t shape[2], strides[2];
};
PyTypeObject* features_type = nullptr;

PyObject* wrap(Matrix&& matrix) {
    auto* self = PyObject_New(FeaturesObject, features_type);
    if (self == nullptr) return nullptr;
    self->matrix = new (std::nothrow) Matrix(std::move(matrix));
    if (self->matrix == nullptr) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    self->shape[0] = static_cast<Py_ssize_t>(self->matrix->rows);
    self->shape[1] = static_cast<Py_ssize_t>(self->matrix->columns);
    self->strides[1] = sizeof(float);
    self->strides[0] = self->shape[1] * self->strides[1];
    return reinterpret_cast<PyObject*>(self);
}

void features_free(PyObject* self) {
    PyTypeObject* const type = Py_TYPE(self);
    delete reinterpret_cast<FeaturesObject*>(self)->matrix;
    PyObject_Free(self);
    Py_DECREF(type);
}

int features_buffer(PyObject* object, Py_buffer* view, int flags) {
    auto* self = reinterpret_cast<FeaturesObject*>(object);
    if ((flags & PyBUF_WRITABLE) != 0) {
        PyErr_SetString(PyExc_BufferError, "Features cannot be changed; make a copy");
        view->obj = nullptr;
        return -1;
    }
    static float nothing = 0;
    static char format[] = "f";
    auto& values = self->matrix->values;
    view->buf = values.empty() ? &nothing : values.data();
    view->obj = Py_NewRef(object);
    view->len = static_cast<Py_ssize_t>(values.size() * sizeof(float));
    view->itemsize = sizeof(float);
    view->readonly = 1;
    view->ndim = 2;
    view->format = (flags & PyBUF_FORMAT) != 0 ? format : nullptr;
    view->shape = (flags & PyBUF_ND) != 0 ? self->shape : nullptr;
    view->strides = (flags & PyBUF_STRIDES) == PyBUF_STRIDES ? self->strides : nullptr;
    view->suboffsets = nullptr;
    view->internal = nullptr;
    return 0;
}

PyObject* features_shape(PyObject* object, void*) {
    auto* self = reinterpret_cast<FeaturesObject*>(object);
    return Py_BuildValue("(nn)", self->shape[0], self->shape[1]);
}
PyObject* features_tolist(PyObject* object, PyObject*) {
    const Matrix& m = *reinterpret_cast<FeaturesObject*>(object)->matrix;
    PyObject* const rows = PyList_New(static_cast<Py_ssize_t>(m.rows));
    for (std::size_t r = 0; rows != nullptr && r < m.rows; ++r) {
        PyObject* const row = PyList_New(static_cast<Py_ssize_t>(m.columns));
        if (row == nullptr) {
            Py_DECREF(rows);
            return nullptr;
        }
        PyList_SetItem(rows, static_cast<Py_ssize_t>(r), row);
        for (std::size_t c = 0; c < m.columns; ++c) {
            PyObject* const value = PyFloat_FromDouble(static_cast<double>(m[r][c]));
            if (value == nullptr) {
                Py_DECREF(rows);
                return nullptr;
            }
            PyList_SetItem(row, static_cast<Py_ssize_t>(c), value);
        }
    }
    return rows;
}
PyObject* features_repr(PyObject* object) {
    auto* self = reinterpret_cast<FeaturesObject*>(object);
    return PyUnicode_FromFormat("<audiofeat.Features with %zd frames of %zd values>",
                                self->shape[0], self->shape[1]);
}

// Input

/// A signal given from Python. Refers to the caller's memory if it holds 32-bit floats,
/// and converts it otherwise.
class Signal {
public:
    ~Signal() {
        if (view_.obj != nullptr) PyBuffer_Release(&view_);
    }
    /// False with a Python error if the object is not suitable.
    bool open(PyObject* object) {
        if (PyObject_GetBuffer(object, &view_, PyBUF_ND | PyBUF_FORMAT) != 0) return false;
        if (view_.ndim != 1) {
            PyErr_SetString(PyExc_ValueError, "the signal must have one dimension (mono)");
            return false;
        }
        const std::string_view format = view_.format != nullptr ? view_.format : "B";
        const auto count = static_cast<std::size_t>(view_.shape[0]);
        if (format == "f") {
            samples_ = {static_cast<const float*>(view_.buf), count};
        } else if (format == "d") {
            convert<double>(count, 1);
        } else if (format == "h") {
            convert<std::int16_t>(count, 1.0f / 32768);
        } else {
            PyErr_SetString(PyExc_TypeError,
                            "the samples must be 32-bit or 64-bit floats or 16-bit integers");
            return false;
        }
        return true;
    }
    std::span<const float> samples() const { return samples_; }

private:
    template <typename T>
    void convert(std::size_t count, float scale) {
        const auto* const from = static_cast<const T*>(view_.buf);
        converted_.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            converted_[i] = static_cast<float>(from[i]) * scale;
        }
        samples_ = converted_;
    }

    Py_buffer view_{};
    std::vector<float> converted_;
    std::span<const float> samples_;
};

/// Runs compute(samples) without holding up other Python threads.
template <typename Compute>
PyObject* on_signal(PyObject* object, Compute&& compute) {
    try {
        Signal signal;
        if (!signal.open(object)) return nullptr;
        Matrix result;
        std::exception_ptr error;
        Py_BEGIN_ALLOW_THREADS
        try {
            result = compute(signal.samples());
        } catch (...) {
            error = std::current_exception();
        }
        Py_END_ALLOW_THREADS
        if (error) std::rethrow_exception(error);
        return wrap(std::move(result));
    } catch (...) {
        set_error();
        return nullptr;
    }
}

// Extractor

struct ExtractorObject {
    PyObject_HEAD
    Extractor* extractor;
};

PyObject* extractor_new(PyTypeObject* type, PyObject* args, PyObject* kwargs) {
    Config c;
    const char* window = "hann";
    Py_ssize_t fft_size = 2048, hop = 512, window_size = 0, mels = 128, mfccs = 20, threads = 1;
    int center = 1, htk = 0;
    static const char* names[] = {"sample_rate", "fft_size", "hop",   "window_size", "window",
                                  "center",      "mels",     "low",   "high",        "htk",
                                  "mfccs",       "top_db",   "threads", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "|$dnnnspnddpnfn", const_cast<char**>(names),
                                     &c.sample_rate, &fft_size, &hop, &window_size, &window,
                                     &center, &mels, &c.low, &c.high, &htk, &mfccs, &c.top_db,
                                     &threads)) {
        return nullptr;
    }
    if (fft_size < 0 || hop < 0 || window_size < 0 || mels < 0 || mfccs < 0 || threads < 0 ||
        threads > 1024) {
        PyErr_SetString(PyExc_ValueError, "a size is negative, or there are over 1024 threads");
        return nullptr;
    }
    const std::string_view name = window;
    if (name == "hann") c.window = audiofeat::Window::hann;
    else if (name == "hamming") c.window = audiofeat::Window::hamming;
    else if (name == "rectangular") c.window = audiofeat::Window::rectangular;
    else {
        PyErr_SetString(PyExc_ValueError, "window must be 'hann', 'hamming' or 'rectangular'");
        return nullptr;
    }
    c.fft_size = static_cast<std::size_t>(fft_size);
    c.hop = static_cast<std::size_t>(hop);
    c.window_size = static_cast<std::size_t>(window_size);
    c.mels = static_cast<std::size_t>(mels);
    c.mfccs = static_cast<std::size_t>(mfccs);
    c.threads = static_cast<std::size_t>(threads);
    c.center = center != 0;
    c.htk = htk != 0;

    PyObject* const self = PyType_GenericAlloc(type, 0);
    if (self == nullptr) return nullptr;
    try {
        reinterpret_cast<ExtractorObject*>(self)->extractor = new Extractor(c);
    } catch (...) {
        set_error();
        Py_DECREF(self);
        return nullptr;
    }
    return self;
}
void extractor_free(PyObject* self) {
    PyTypeObject* const type = Py_TYPE(self);
    delete reinterpret_cast<ExtractorObject*>(self)->extractor;
    type->tp_free(self);
    Py_DECREF(type);
}

template <Matrix (Extractor::*Method)(std::span<const float>) const>
PyObject* extract(PyObject* self, PyObject* signal) {
    const Extractor& extractor = *reinterpret_cast<ExtractorObject*>(self)->extractor;
    return on_signal(signal, [&](std::span<const float> s) { return (extractor.*Method)(s); });
}
PyObject* mel_weights(PyObject* self, PyObject*) {
    try {
        return wrap(reinterpret_cast<ExtractorObject*>(self)->extractor->mel_weights());
    } catch (...) {
        set_error();
        return nullptr;
    }
}

PyObject* patches(PyObject*, PyObject* args, PyObject* kwargs) {
    PyObject* signal = nullptr;
    Py_ssize_t length = 0, hop = 0;
    static const char* names[] = {"signal", "length", "hop", nullptr};
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "Onn", const_cast<char**>(names), &signal,
                                     &length, &hop)) {
        return nullptr;
    }
    if (length <= 0 || hop <= 0) {
        PyErr_SetString(PyExc_ValueError, "length and hop must be positive");
        return nullptr;
    }
    return on_signal(signal, [&](std::span<const float> s) {
        return audiofeat::patches(s, static_cast<std::size_t>(length), static_cast<std::size_t>(hop));
    });
}

template <typename F>
void* slot(F* function) {
    return reinterpret_cast<void*>(function);
}

PyMethodDef features_methods[] = {
    {"tolist", features_tolist, METH_NOARGS, "The values as a list of rows."},
    {nullptr, nullptr, 0, nullptr}};
PyGetSetDef features_properties[] = {
    {"shape", features_shape, nullptr, "(frames, values per frame)", nullptr},
    {nullptr, nullptr, nullptr, nullptr, nullptr}};
PyType_Slot features_slots[] = {
    {Py_tp_dealloc, slot(features_free)},     {Py_tp_repr, slot(features_repr)},
    {Py_tp_methods, features_methods},        {Py_tp_getset, features_properties},
    {Py_bf_getbuffer, slot(features_buffer)}, {0, nullptr}};
PyType_Spec features_spec{"audiofeat.Features", sizeof(FeaturesObject), 0,
                          Py_TPFLAGS_DEFAULT | Py_TPFLAGS_DISALLOW_INSTANTIATION, features_slots};

PyMethodDef extractor_methods[] = {
    {"spectrogram", extract<&Extractor::spectrogram>, METH_O, "Power per frequency."},
    {"mel", extract<&Extractor::mel>, METH_O, "Power per mel band."},
    {"log_mel", extract<&Extractor::log_mel>, METH_O, "Mel bands in decibels."},
    {"mfcc", extract<&Extractor::mfcc>, METH_O, "Mel-frequency cepstral coefficients."},
    {"mel_weights", mel_weights, METH_NOARGS, "Weight of each frequency in each mel band."},
    {nullptr, nullptr, 0, nullptr}};
char extractor_doc[] =
    "Extractor(*, sample_rate=22050, fft_size=2048, hop=512, window_size=0, window='hann',\n"
    "          center=True, mels=128, low=0, high=0, htk=False, mfccs=20, top_db=80, threads=1)\n"
    "\n"
    "Computes features of mono signals. Keep it and use it for many of them.";
PyType_Slot extractor_slots[] = {{Py_tp_new, slot(extractor_new)},
                                 {Py_tp_dealloc, slot(extractor_free)},
                                 {Py_tp_methods, extractor_methods},
                                 {Py_tp_doc, extractor_doc},
                                 {0, nullptr}};
PyType_Spec extractor_spec{"audiofeat.Extractor", sizeof(ExtractorObject), 0, Py_TPFLAGS_DEFAULT,
                           extractor_slots};

PyMethodDef module_methods[] = {
    {"patches", reinterpret_cast<PyCFunction>(reinterpret_cast<void (*)()>(patches)),
     METH_VARARGS | METH_KEYWORDS, "patches(signal, length, hop): overlapping pieces of a signal."},
    {nullptr, nullptr, 0, nullptr}};
PyModuleDef module_definition{PyModuleDef_HEAD_INIT,
                              "audiofeat",
                              "Fast audio features: spectrograms, mel spectrograms and MFCCs.",
                              -1,
                              module_methods,
                              nullptr,
                              nullptr,
                              nullptr,
                              nullptr};

}  // namespace

PyMODINIT_FUNC PyInit_audiofeat() {
    PyObject* const module = PyModule_Create(&module_definition);
    if (module == nullptr) return nullptr;
    features_type = reinterpret_cast<PyTypeObject*>(PyType_FromSpec(&features_spec));
    PyObject* const extractor = PyType_FromSpec(&extractor_spec);
    if (features_type == nullptr || extractor == nullptr ||
        PyModule_AddObjectRef(module, "Features", reinterpret_cast<PyObject*>(features_type)) < 0 ||
        PyModule_AddObjectRef(module, "Extractor", extractor) < 0 ||
        PyModule_AddStringConstant(module, "__version__", "0.1.0") < 0) {
        Py_XDECREF(extractor);
        Py_DECREF(module);
        return nullptr;
    }
    Py_DECREF(extractor);
    return module;
}
