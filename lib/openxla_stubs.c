#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>
#include "openxla.h"

static const ox_api *api;
static char loaded_path[PATH_MAX];
static pthread_mutex_t loader_mutex = PTHREAD_MUTEX_INITIALIZER;
CAMLprim value caml_ox_load(value path);

static void raise_error(const char *message) {
  const value *exception = caml_named_value("ocaml_openxla.error");
  if (exception) caml_raise_with_string(*exception, message);
  caml_failwith(message);
}

/* Never unload XLA: it may have process-wide threads and registrations. */
static int try_library(const char *path, char *error, size_t error_size) {
  void *library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  if (!library) {
    snprintf(error, error_size, "%s", dlerror());
    return 0;
  }
  dlerror();
  const ox_api *(*get_api)(int) = (const ox_api *(*)(int))dlsym(library, "ocaml_openxla_get_api");
  const char *problem = dlerror();
  if (problem) {
    snprintf(error, error_size, "%s", problem);
    return -1;
  }
  const ox_api *loaded = get_api(OX_ABI_VERSION);
  if (!loaded || loaded->size != sizeof(ox_api)) {
    snprintf(error, error_size, "OpenXLA backend ABI mismatch: %s", path);
    return -1;
  }
  api = loaded;
  if (!realpath(path, loaded_path)) snprintf(loaded_path, sizeof(loaded_path), "%s", path);
  return 1;
}

static int try_directory(const char *dir, const char *suffix, char *error, size_t size) {
  char path[PATH_MAX];
  if (snprintf(path, sizeof(path), "%s/%s", dir, suffix) >= (int)sizeof(path)) return 0;
  return try_library(path, error, size);
}

static int locate_backend(char *error, size_t size) {
  const char *explicit_path = getenv("OPENXLA_LIBRARY");
  if (explicit_path && *explicit_path) return try_library(explicit_path, error, size);
  int found = try_library("libopenxla.so", error, size);
  if (found) return found;

  /* Bytecode: beside dllopenxla_stubs.so. Native: beside the executable or
     in its sibling lib/stublibs directory. The native/ path is for dune exec. */
  Dl_info info;
  if (dladdr((void *)&caml_ox_load, &info) && info.dli_fname) {
    char dir[PATH_MAX];
    if (realpath(info.dli_fname, dir)) {
      char *slash = strrchr(dir, '/');
      if (slash) {
        *slash = '\0';
        const char *suffixes[] = {"libopenxla.so", "../native/libopenxla.so", "../lib/stublibs/libopenxla.so"};
        for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); ++i) {
          found = try_directory(dir, suffixes[i], error, size);
          if (found) return found;
        }
      }
    }
  }
  const char *switch_prefix = getenv("OPAM_SWITCH_PREFIX");
  if (switch_prefix && *switch_prefix) {
    found = try_directory(switch_prefix, "lib/stublibs/libopenxla.so", error, size);
    if (found) return found;
  }
  const char *search = getenv("CAML_LD_LIBRARY_PATH");
  if (search && *search) {
    char *copy = strdup(search);
    if (!copy) { snprintf(error, size, "Out of memory locating OpenXLA"); return -1; }
    char *state;
    for (char *dir = strtok_r(copy, ":", &state); dir; dir = strtok_r(NULL, ":", &state)) {
      found = try_directory(dir, "libopenxla.so", error, size);
      if (found) { free(copy); return found; }
    }
    free(copy);
  }
  snprintf(error, size, "Cannot find libopenxla.so; build/install the native backend, set OPENXLA_LIBRARY, or call Openxla.Backend.load");
  return 0;
}

static void ensure_backend(const char *requested) {
  char error[2048] = {0};
  int ok = 1;
  pthread_mutex_lock(&loader_mutex);
  if (api) {
    if (requested) {
      char canonical[PATH_MAX];
      const char *name = realpath(requested, canonical) ? canonical : requested;
      if (strcmp(name, loaded_path) != 0) {
        snprintf(error, sizeof(error), "An OpenXLA backend is already loaded; it cannot be replaced");
        ok = 0;
      }
    }
  } else {
    ok = (requested ? try_library(requested, error, sizeof(error)) : locate_backend(error, sizeof(error))) == 1;
  }
  pthread_mutex_unlock(&loader_mutex);
  if (!ok) raise_error(error);
}

struct handle { void *pointer; int kind; };
#define Handle(v) (*(struct handle **)Data_custom_val(v))

static void finalize(value v) {
  struct handle *h = Handle(v);
  if (h) {
    if (h->pointer) api->destroy(h->kind, h->pointer);
    free(h);
  }
}
static struct custom_operations handle_ops = {
  "ocaml_openxla.handle.v1", finalize, custom_compare_default,
  custom_hash_default, custom_serialize_default, custom_deserialize_default,
  custom_compare_ext_default, custom_fixed_length_default
};
static value allocate_handle(int kind, size_t memory) {
  CAMLparam0();
  CAMLlocal1(v);
  v = caml_alloc_custom_mem(&handle_ops, sizeof(struct handle *), memory);
  Handle(v) = NULL;
  struct handle *h = calloc(1, sizeof(struct handle));
  if (!h) caml_raise_out_of_memory();
  h->kind = kind;
  Handle(v) = h;
  CAMLreturn(v);
}
static void *get_handle(value v, int kind) {
  if (Custom_ops_val(v) != &handle_ops || Handle(v)->kind != kind || !Handle(v)->pointer)
    caml_invalid_argument("Openxla: invalid native handle");
  return Handle(v)->pointer;
}
static void check(int status) { if (status) raise_error(api->error()); }
/* Preserve errors before reacquiring the runtime, which can run signal handlers.
   Native results are attached to stable C-heap owners before that point too:
   an asynchronous OCaml exception must not orphan a newly created resource. */
static void save_error(int status, char *error, size_t size) {
  if (status) snprintf(error, size, "%s", api->error());
}
static int dimensions(value array, int64_t *dims) {
  mlsize_t count = Wosize_val(array);
  if (count > OX_MAX_RANK) caml_invalid_argument("Openxla: maximum rank is 16");
  for (mlsize_t i = 0; i < count; ++i) dims[i] = Long_val(Field(array, i));
  return (int)count;
}
static void bigarray_shape(value array, ox_shape *shape) {
  struct caml_ba_array *ba = Caml_ba_array_val(array);
  if ((ba->flags & CAML_BA_LAYOUT_MASK) != CAML_BA_C_LAYOUT)
    caml_invalid_argument("Openxla: expected a C-layout Bigarray");
  switch (ba->flags & CAML_BA_KIND_MASK) {
    case CAML_BA_FLOAT32: shape->dtype = OX_F32; break;
    case CAML_BA_FLOAT64: shape->dtype = OX_F64; break;
    case CAML_BA_INT32: shape->dtype = OX_S32; break;
    case CAML_BA_INT64: shape->dtype = OX_S64; break;
    default: caml_invalid_argument("Openxla: unsupported Bigarray kind");
  }
  if (ba->num_dims > OX_MAX_RANK) caml_invalid_argument("Openxla: maximum rank is 16");
  shape->rank = ba->num_dims;
  for (int i = 0; i < shape->rank; ++i) shape->dims[i] = ba->dim[i];
}
static size_t shape_bytes(const ox_shape *shape) {
  size_t size = shape->dtype == OX_F64 || shape->dtype == OX_S64 ? 8 : 4;
  for (int i = 0; i < shape->rank; ++i) {
    if (shape->dims[i] < 0 || (shape->dims[i] && size > SIZE_MAX / (uint64_t)shape->dims[i]))
      caml_invalid_argument("Openxla: tensor byte size overflows");
    size *= (size_t)shape->dims[i];
  }
  return size;
}
static value export_shape(const ox_shape *shape) {
  CAMLparam0();
  CAMLlocal2(result, dims);
  dims = caml_alloc(shape->rank, 0);
  for (int i = 0; i < shape->rank; ++i) {
    if (shape->dims[i] > Max_long) caml_failwith("Openxla: dimension exceeds OCaml integer range");
    Store_field(dims, i, Val_long(shape->dims[i]));
  }
  result = caml_alloc_tuple(2);
  Store_field(result, 0, Val_int(shape->dtype));
  Store_field(result, 1, dims);
  CAMLreturn(result);
}

CAMLprim value caml_ox_load(value path) {
  CAMLparam1(path);
  if (strlen(String_val(path)) != caml_string_length(path)) caml_invalid_argument("Openxla: library path contains NUL");
  ensure_backend(String_val(path));
  CAMLreturn(Val_unit);
}
CAMLprim value caml_ox_client(value unit) {
  CAMLparam1(unit);
  CAMLlocal1(result);
  ensure_backend(NULL);
  result = allocate_handle(OX_CLIENT, 1024 * 1024);
  struct handle *owner = Handle(result);
  char error[4096];
  caml_enter_blocking_section();
  int status = api->client_create(&owner->pointer);
  save_error(status, error, sizeof(error));
  caml_leave_blocking_section();
  if (status) raise_error(error);
  CAMLreturn(result);
}
CAMLprim value caml_ox_device_count(value client) {
  CAMLparam1(client);
  int count;
  check(api->client_device_count(get_handle(client, OX_CLIENT), &count));
  CAMLreturn(Val_int(count));
}
CAMLprim value caml_ox_buffer(value client, value array) {
  CAMLparam2(client, array);
  CAMLlocal1(result);
  ox_shape shape;
  bigarray_shape(array, &shape);
  size_t bytes = caml_ba_byte_size(Caml_ba_array_val(array));
  result = allocate_handle(OX_BUFFER, bytes);
  void *c = get_handle(client, OX_CLIENT), *data = Caml_ba_data_val(array);
  struct handle *owner = Handle(result);
  char error[4096];
  caml_enter_blocking_section();
  int status = api->buffer_create(c, &shape, data, bytes, &owner->pointer);
  save_error(status, error, sizeof(error));
  caml_leave_blocking_section();
  if (status) raise_error(error);
  CAMLreturn(result);
}
CAMLprim value caml_ox_buffer_shape(value buffer) {
  CAMLparam1(buffer);
  ox_shape shape;
  check(api->buffer_shape(get_handle(buffer, OX_BUFFER), &shape));
  CAMLreturn(export_shape(&shape));
}
CAMLprim value caml_ox_buffer_copy(value buffer, value array) {
  CAMLparam2(buffer, array);
  ox_shape expected, actual;
  void *b = get_handle(buffer, OX_BUFFER);
  check(api->buffer_shape(b, &expected));
  bigarray_shape(array, &actual);
  if (expected.dtype != actual.dtype || expected.rank != actual.rank ||
      memcmp(expected.dims, actual.dims, expected.rank * sizeof(int64_t)) != 0)
    caml_invalid_argument("Openxla: destination shape or kind does not match buffer");
  void *data = Caml_ba_data_val(array);
  size_t bytes = caml_ba_byte_size(Caml_ba_array_val(array));
  char error[4096];
  caml_enter_blocking_section();
  int status = api->buffer_copy(b, data, bytes);
  save_error(status, error, sizeof(error));
  caml_leave_blocking_section();
  if (status) raise_error(error);
  CAMLreturn(Val_unit);
}
CAMLprim value caml_ox_builder(value name) {
  CAMLparam1(name);
  CAMLlocal1(result);
  ensure_backend(NULL);
  result = allocate_handle(OX_BUILDER, 65536);
  void *out = NULL;
  check(api->builder_create(String_val(name), &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_parameter(value builder, value dtype, value dims, value index, value name) {
  CAMLparam5(builder, dtype, dims, index, name);
  CAMLlocal1(result);
  ox_shape shape = {.dtype = Int_val(dtype)};
  shape.rank = dimensions(dims, shape.dims);
  result = allocate_handle(OX_OP, 1024);
  void *out = NULL;
  check(api->parameter(get_handle(builder, OX_BUILDER), Long_val(index), &shape, String_val(name), &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_constant(value builder, value array) {
  CAMLparam2(builder, array);
  CAMLlocal1(result);
  ox_shape shape;
  bigarray_shape(array, &shape);
  size_t bytes = caml_ba_byte_size(Caml_ba_array_val(array));
  result = allocate_handle(OX_OP, bytes + 1024);
  void *out = NULL;
  check(api->constant(get_handle(builder, OX_BUILDER), &shape, Caml_ba_data_val(array), bytes, &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_binary(value operation, value lhs, value rhs) {
  CAMLparam3(operation, lhs, rhs);
  CAMLlocal1(result);
  result = allocate_handle(OX_OP, 1024);
  void *out = NULL;
  check(api->binary(Int_val(operation), get_handle(lhs, OX_OP), get_handle(rhs, OX_OP), &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_unary(value operation, value operand) {
  CAMLparam2(operation, operand);
  CAMLlocal1(result);
  result = allocate_handle(OX_OP, 1024);
  void *out = NULL;
  check(api->unary(Int_val(operation), get_handle(operand, OX_OP), &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
#define AXIS_OPERATION(name, field) \
CAMLprim value name(value operand, value axes) { \
  CAMLparam2(operand, axes); CAMLlocal1(result); \
  int64_t dims[OX_MAX_RANK]; int count = dimensions(axes, dims); \
  result = allocate_handle(OX_OP, 1024); void *out = NULL; \
  check(api->field(get_handle(operand, OX_OP), count, dims, &out)); \
  Handle(result)->pointer = out; CAMLreturn(result); \
}
AXIS_OPERATION(caml_ox_reshape, reshape)
AXIS_OPERATION(caml_ox_transpose, transpose)
AXIS_OPERATION(caml_ox_reduce_sum, reduce_sum)

CAMLprim value caml_ox_broadcast(value operand, value dims, value axes) {
  CAMLparam3(operand, dims, axes);
  CAMLlocal1(result);
  int64_t shape[OX_MAX_RANK], mapping[OX_MAX_RANK];
  int rank = dimensions(dims, shape), count = dimensions(axes, mapping);
  result = allocate_handle(OX_OP, 1024);
  void *out = NULL;
  check(api->broadcast(get_handle(operand, OX_OP), rank, shape, count, mapping, &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_convert(value operand, value dtype) {
  CAMLparam2(operand, dtype);
  CAMLlocal1(result);
  result = allocate_handle(OX_OP, 1024);
  void *out = NULL;
  check(api->convert(get_handle(operand, OX_OP), Int_val(dtype), &out));
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_op_shape(value operand) {
  CAMLparam1(operand);
  ox_shape shape;
  check(api->op_shape(get_handle(operand, OX_OP), &shape));
  CAMLreturn(export_shape(&shape));
}
CAMLprim value caml_ox_computation(value roots, value tuple) {
  CAMLparam2(roots, tuple);
  CAMLlocal1(result);
  mlsize_t count = Wosize_val(roots);
  if (count < 1 || count > INT_MAX) caml_invalid_argument("Openxla: invalid root count");
  result = allocate_handle(OX_COMPUTATION, 1024 * 1024);
  /* Validate before allocating C storage, so exceptions cannot leak it. */
  for (mlsize_t i = 0; i < count; ++i) (void)get_handle(Field(roots, i), OX_OP);
  void **values = malloc(count * sizeof(void *));
  if (!values) caml_raise_out_of_memory();
  for (mlsize_t i = 0; i < count; ++i) values[i] = get_handle(Field(roots, i), OX_OP);
  void *out = NULL;
  int status = api->computation_build(values, count, Bool_val(tuple), &out);
  free(values);
  check(status);
  Handle(result)->pointer = out;
  CAMLreturn(result);
}
CAMLprim value caml_ox_compile(value client, value computation) {
  CAMLparam2(client, computation);
  CAMLlocal1(result);
  result = allocate_handle(OX_EXECUTABLE, 16 * 1024 * 1024);
  void *c = get_handle(client, OX_CLIENT), *comp = get_handle(computation, OX_COMPUTATION);
  struct handle *owner = Handle(result);
  char error[4096];
  caml_enter_blocking_section();
  int status = api->compile(c, comp, &owner->pointer);
  save_error(status, error, sizeof(error));
  caml_leave_blocking_section();
  if (status) raise_error(error);
  CAMLreturn(result);
}
CAMLprim value caml_ox_execute(value executable, value arguments) {
  CAMLparam2(executable, arguments);
  CAMLlocal2(result, item);
  void *e = get_handle(executable, OX_EXECUTABLE);
  int inputs, outputs;
  check(api->executable_counts(e, &inputs, &outputs));
  if (Wosize_val(arguments) != (mlsize_t)inputs) caml_invalid_argument("Openxla: incorrect number of executable arguments");
  for (int i = 0; i < inputs; ++i) (void)get_handle(Field(arguments, i), OX_BUFFER);
  result = caml_alloc(outputs, 0);
  for (int i = 0; i < outputs; ++i) Store_field(result, i, Val_unit);
  for (int i = 0; i < outputs; ++i) {
    ox_shape shape;
    check(api->executable_output_shape(e, i, &shape));
    item = allocate_handle(OX_BUFFER, shape_bytes(&shape));
    Store_field(result, i, item);
  }
  void **args = calloc(inputs ? inputs : 1, sizeof(void *));
  void **out = calloc(outputs ? outputs : 1, sizeof(void *));
  struct handle **owners = calloc(outputs ? outputs : 1, sizeof(struct handle *));
  if (!args || !out || !owners) { free(args); free(out); free(owners); caml_raise_out_of_memory(); }
  for (int i = 0; i < inputs; ++i) args[i] = get_handle(Field(arguments, i), OX_BUFFER);
  for (int i = 0; i < outputs; ++i) owners[i] = Handle(Field(result, i));
  char error[4096];
  caml_enter_blocking_section();
  int status = api->execute(e, args, inputs, out);
  save_error(status, error, sizeof(error));
  for (int i = 0; i < outputs; ++i) owners[i]->pointer = out[i];
  free(args);
  free(out);
  free(owners);
  caml_leave_blocking_section();
  if (status) raise_error(error);
  CAMLreturn(result);
}
