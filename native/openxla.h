#ifndef OCAML_OPENXLA_H
#define OCAML_OPENXLA_H

#include <stddef.h>
#include <stdint.h>

/* Private, versioned C boundary. C++ objects never cross into OCaml. */
#define OX_ABI_VERSION 1
#define OX_MAX_RANK 16
enum ox_kind { OX_CLIENT, OX_BUILDER, OX_OP, OX_COMPUTATION, OX_BUFFER, OX_EXECUTABLE };
enum ox_dtype { OX_F32, OX_F64, OX_S32, OX_S64 };
enum ox_binary { OX_ADD, OX_SUB, OX_MUL, OX_DIV, OX_MIN, OX_MAX, OX_DOT };
enum ox_unary { OX_NEG, OX_EXP, OX_LOG, OX_TANH, OX_SQRT, OX_ABS };

typedef struct {
  int dtype;
  int rank;
  int64_t dims[OX_MAX_RANK];
} ox_shape;

/* Fallible calls return 0 on success, otherwise error() describes the failure.
   Error strings belong to the calling thread and last until its next call. */
typedef struct {
  size_t size;
  const char *(*error)(void);
  void (*destroy)(int kind, void *handle);
  int (*client_create)(void **out);
  int (*client_device_count)(void *client, int *out);
  int (*buffer_create)(void *client, const ox_shape *shape, const void *data,
                       size_t bytes, void **out);
  int (*buffer_shape)(void *buffer, ox_shape *out);
  int (*buffer_copy)(void *buffer, void *data, size_t bytes);
  int (*builder_create)(const char *name, void **out);
  int (*parameter)(void *builder, int64_t index, const ox_shape *shape,
                   const char *name, void **out);
  int (*constant)(void *builder, const ox_shape *shape, const void *data,
                  size_t bytes, void **out);
  int (*binary)(int operation, void *lhs, void *rhs, void **out);
  int (*unary)(int operation, void *operand, void **out);
  int (*reshape)(void *operand, int rank, const int64_t *dims, void **out);
  int (*transpose)(void *operand, int rank, const int64_t *permutation, void **out);
  int (*broadcast)(void *operand, int rank, const int64_t *dims,
                   int axes_count, const int64_t *axes, void **out);
  int (*reduce_sum)(void *operand, int count, const int64_t *axes, void **out);
  int (*convert)(void *operand, int dtype, void **out);
  int (*op_shape)(void *operand, ox_shape *out);
  int (*computation_build)(void *const *roots, int count, int tuple, void **out);
  int (*compile)(void *client, void *computation, void **out);
  int (*executable_counts)(void *executable, int *inputs, int *outputs);
  int (*executable_output_shape)(void *executable, int index, ox_shape *out);
  int (*execute)(void *executable, void *const *arguments, int count, void **outputs);
} ox_api;

#ifdef __cplusplus
extern "C" {
#endif
const ox_api *ocaml_openxla_get_api(int version);
#ifdef __cplusplus
}
#endif
#endif
