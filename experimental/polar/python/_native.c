/*
 * Copyright (c) 2026 The SEMQ Group Inc.
 * Licensed under the PolyForm Noncommercial License 1.0.0. See LICENSE.md for terms.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <string.h>
#include "polar.h"

static int read_block(PyObject* data, uint32_t* d) {
    if (!PyBytes_CheckExact(data)) {
        PyErr_SetString(PyExc_TypeError, "expected immutable POL1 bytes");
        return 0;
    }
    const Py_ssize_t size = PyBytes_GET_SIZE(data);
    const uint8_t* src = (const uint8_t*)PyBytes_AS_STRING(data);
    if (size < POLAR_PROFILE_BYTES ||
        polar_read_profile(src, POLAR_PROFILE_BYTES, d) != POLAR_OK ||
        (size - POLAR_PROFILE_BYTES) % (Py_ssize_t)(*d / 2u) != 0) {
        PyErr_SetString(PyExc_ValueError, "invalid POL1 descriptor or truncated row");
        return 0;
    }
    return 1;
}

static PyObject* dimension(PyObject* self, PyObject* data) {
    (void)self;
    uint32_t d;
    return read_block(data, &d) ? PyLong_FromUnsignedLong(d) : NULL;
}

enum conversion { ENCODE, UNIT, RAW };

static PyObject* failed(int status) {
    if (status == POLAR_FP_ENV)
        PyErr_SetString(PyExc_FloatingPointError, "POL1 requires round-to-nearest and gradual underflow");
    else
        PyErr_SetString(PyExc_ValueError, "invalid POL1 input");
    return NULL;
}

/* Byte strings need not be float-aligned. Stage one row in aligned scratch space. */
static PyObject* convert(PyObject* data, uint32_t d, enum conversion op) {
    const int encode = op == ENCODE;
    const Py_ssize_t stride = (Py_ssize_t)(d / 2u);
    const Py_ssize_t width = (Py_ssize_t)d * (Py_ssize_t)(op == RAW ? sizeof(double) : sizeof(float));
    const Py_ssize_t size = PyBytes_GET_SIZE(data);
    const Py_ssize_t count = encode ? size / width : (size - POLAR_PROFILE_BYTES) / stride;
    if (!encode && count > PY_SSIZE_T_MAX / width)
        return PyErr_NoMemory();
    /* Encoded rows occupy 1/8 the input bytes, so the header always fits. */
    PyObject* result = PyBytes_FromStringAndSize(
        NULL, encode ? POLAR_PROFILE_BYTES + count * stride : count * width);
    if (!result)
        return NULL;
    const uint8_t* src = (const uint8_t*)PyBytes_AS_STRING(data);
    uint8_t* dst = (uint8_t*)PyBytes_AS_STRING(result);
    if (encode) {
        polar_write_profile(d, dst, POLAR_PROFILE_BYTES);
        dst += POLAR_PROFILE_BYTES;
    } else {
        src += POLAR_PROFILE_BYTES;
    }
    if (!count)
        return result;
    void* row = PyMem_Malloc((size_t)width);
    if (!row) {
        Py_DECREF(result);
        return PyErr_NoMemory();
    }
    int status = POLAR_OK;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < count; ++i) {
        if (encode) {
            memcpy(row, src + i * width, (size_t)width);
            status = polar_encode(d, row, dst + i * stride, (size_t)stride);
        } else {
            status = op == RAW ? polar_decode(d, src + i * stride, (size_t)stride, row)
                               : polar_decode_unit(d, src + i * stride, (size_t)stride, row);
            if (status == POLAR_OK)
                memcpy(dst + i * width, row, (size_t)width);
        }
        if (status != POLAR_OK)
            break;
    }
    Py_END_ALLOW_THREADS
    PyMem_Free(row);
    if (status == POLAR_OK)
        return result;
    Py_DECREF(result);
    return failed(status);
}

static PyObject* encode_rows(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* data;
    Py_ssize_t dimension_arg;
    if (!PyArg_ParseTuple(args, "O!n:encode", &PyBytes_Type, &data, &dimension_arg))
        return NULL;
    uint8_t descriptor[POLAR_PROFILE_BYTES];
    if (dimension_arg < 0 || (size_t)dimension_arg > UINT32_MAX ||
        polar_write_profile((uint32_t)dimension_arg, descriptor, sizeof(descriptor)) != POLAR_OK ||
        PyBytes_GET_SIZE(data) % (dimension_arg * (Py_ssize_t)sizeof(float)) != 0) {
        PyErr_SetString(PyExc_ValueError, "invalid POL1 dimension or truncated float32 row");
        return NULL;
    }
    return convert(data, (uint32_t)dimension_arg, ENCODE);
}

static PyObject* decode_rows(PyObject* self, PyObject* args) {
    (void)self;
    PyObject* data;
    int unit;
    uint32_t d;
    if (!PyArg_ParseTuple(args, "Op:decode", &data, &unit) || !read_block(data, &d))
        return NULL;
    return convert(data, d, unit ? UNIT : RAW);
}

/* Both input blocks are immutable. Only the new score array is writable.
 * Validate the buffer independently of Python's shape and space checks. */
static PyObject* score_rows(PyObject* self, PyObject* args) {
    (void)self;
    PyObject *queries, *rows, *out;
    uint32_t d, other;
    if (!PyArg_ParseTuple(args, "OOO:score", &queries, &rows, &out) ||
        !read_block(queries, &d) || !read_block(rows, &other))
        return NULL;
    if (d != other) {
        PyErr_SetString(PyExc_ValueError, "incompatible POL1 dimensions");
        return NULL;
    }
    const size_t qbytes = (size_t)PyBytes_GET_SIZE(queries) - POLAR_PROFILE_BYTES;
    const size_t rbytes = (size_t)PyBytes_GET_SIZE(rows) - POLAR_PROFILE_BYTES;
    const size_t nq = qbytes / (d / 2u);
    const size_t nr = rbytes / (d / 2u);
    Py_buffer view;
    if (PyObject_GetBuffer(out, &view, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS | PyBUF_FORMAT) < 0)
        return NULL;
    if (strcmp(view.format, "d") || view.itemsize != (Py_ssize_t)sizeof(double) ||
        (uintptr_t)view.buf % sizeof(double) ||
        (nr && nq > (size_t)PY_SSIZE_T_MAX / sizeof(double) / nr) ||
        (size_t)view.len != nq * nr * sizeof(double)) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "expected one native double per query and document");
        return NULL;
    }
    const uint8_t* q = (const uint8_t*)PyBytes_AS_STRING(queries) + POLAR_PROFILE_BYTES;
    const uint8_t* r = (const uint8_t*)PyBytes_AS_STRING(rows) + POLAR_PROFILE_BYTES;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = polar_score_batch(d, q, qbytes, nq, r, rbytes, nr, view.buf);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&view);
    if (status != POLAR_OK)
        return failed(status);
    Py_RETURN_NONE;
}

static PyMethodDef methods[] = {
    {"dimension", dimension, METH_O, "Validate a POL1 block and return its dimension."},
    {"encode", encode_rows, METH_VARARGS, "Encode contiguous native float32 bytes."},
    {"decode", decode_rows, METH_VARARGS, "Decode to unit float32 or raw float64 bytes."},
    {"score", score_rows, METH_VARARGS, "Score two POL1 blocks into a double matrix."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_native", NULL, -1, methods, NULL, NULL, NULL, NULL,
};

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&module);
}
