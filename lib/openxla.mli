(** Build and execute OpenXLA computations on one CPU or NVIDIA GPU.

    Host arrays use C layout and static shapes of rank at most 16.
    Operations retain their builder, and buffers and
    executables retain their client. Builders must not be used concurrently.

    Use [Buffer.with_scope] or [Buffer.release] for deterministic buffer
    cleanup. Unreleased handles have GC finalizers as a fallback.

    Compilation, transfers and execution release the OCaml runtime lock.
    Execution waits for completion. Input donation is opt-in. *)

exception Error of string
(** An error reported by the native backend or its loader. Invalid OCaml
    arguments may also raise [Invalid_argument]. A native graph-construction
    error may leave the builder in an error state; discard that builder. *)

module Backend : sig
  val load : string -> unit
  (** Select a native [libopenxla.so] before the first native operation.
      Normally it is located automatically, or via [OPENXLA_LIBRARY].
      The loaded backend remains resident until process exit. *)
end

module Element_type : sig
  type t = F32 | F64 | S32 | S64 | Pred | S8 | U8 | S16 | U16 | F16 | BF16
  val of_kind : ('a, 'b) Bigarray.kind -> t
  (** [Bigarray.char] represents [Pred] with bytes 0 and 1. Signed and
      unsigned 8- and 16-bit kinds map to their corresponding integers.
      [Bigarray.float16] represents [F16].
      Use the explicit bit-pattern functions for [BF16].
      Raises [Invalid_argument] for unsupported Bigarray kinds. *)

  val to_string : t -> string
end

module Shape : sig @@ portable
  type t : value mod portable contended
  val create : Element_type.t -> int array -> t
  (** Copies the dimensions. *)

  val create_iarray : Element_type.t -> int iarray -> t
  (** Retains the immutable dimensions without copying. *)

  val element_type : t -> Element_type.t [@@zero_alloc]
  val dims : t -> int array
  (** Returns a copy. Scalars have dimensions [[||]]. *)

  val dims_iarray : t -> int iarray [@@zero_alloc]
  (** Returns the immutable dimensions without copying. *)

  val dim : t -> int -> int [@@zero_alloc]
  (** [dim shape i] returns the size of axis [i] (zero-based).
      Raises [Invalid_argument] if [i] is outside the shape. *)

  val rank : t -> int [@@zero_alloc]
  val num_elements : t -> int [@@zero_alloc]
  val to_string : t -> string
end

module Client : sig @@ portable
  type t : value mod portable contended
  val cpu : unit -> t
  val gpu : ?plugin:string -> ?device:int -> ?memory_fraction:float ->
    ?preallocate:bool -> unit -> t
  (** Open a single CUDA device (default ordinal 0, after CUDA_VISIBLE_DEVICES).
      The PJRT plugin path defaults to [OPENXLA_GPU_PLUGIN], then
      [pjrt_c_api_gpu_plugin.so] alongside [libopenxla.so]. Only one CUDA
      plugin can be loaded per process. Failure raises [Error].
      The allocator defaults to growing on demand with a memory fraction of
      0.75. Supply a fraction greater than 0 and at most 1. *)

  val platform_name : t -> string
  val device_kind : t -> string
  val device_count : t -> int
  (** Number of addressable devices. The current API uses the first device. *)

  val bytes_in_use : t -> int64 option
  (** Device allocator bytes currently in use, if the backend reports them.
      This includes allocations outside the bindings and excludes idle pool space. *)
end

module Buffer : sig @@ portable
  type t : value mod portable contended
  val of_bigarray : Client.t -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local ->
    t @ unique
  (** Copies host data; the host array can be mutated after this call returns. *)

  val to_bigarray : t @ local -> kind:('a, 'b) Bigarray.kind ->
    ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t
  (** Returns a fresh C-layout array. The kind must match the buffer's type. *)

  val of_bf16_bits : Client.t ->
    (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local ->
    t @ unique
  val to_bf16_bits : t @ local ->
    (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t
  (** Copy raw bfloat16 bit patterns without a numeric conversion. *)

  val shape : t @ local -> Shape.t

  val retain : t @ local -> t @ unique
  (** Acquire an independent owner of the same device buffer without copying
      tensor data. Use this to keep a result beyond the end of a scope. *)

  val release : t @ local unique -> unit
  (** Consume this handle. Use [shape (borrow_ b)] and similar temporary
      borrows before [release b]. OxCaml rejects later uses of [b].
      Retained handles and active native operations keep the storage alive. *)

  val with_release : t @ local unique -> (t @ local -> 'a) @ local once -> 'a
  (** Transfer ownership to [with_release b f]. It lends the buffer to [f]
      and releases it when [f] returns or raises. *)

  val reference_count : t @ local -> int
  (** Snapshot of live owners, including temporary native borrows.
      For diagnostics only. *)

  val donated_parameter : t @ local -> int option
  (** The input index consumed by PJRT for this aliased output, if any.
      Donation permits reuse but does not guarantee the same device address. *)

  type scope
  val with_scope : (scope @ local -> 'a) @ local once -> 'a
  (** Release all handles registered with this scope on return or exception.
      Only the [_in] functions register handles. Scopes can be nested.
      The callback cannot return a borrowed handle directly. *)

  val with_scope_unique : (scope @ local -> 'a @ unique) @ local once -> 'a @ unique
  (** As [with_scope], preserving ownership of a unique result. Use this
      with [retain] to return a buffer that can be released explicitly. *)

  val of_bigarray_in : scope @ local -> Client.t ->
    ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local -> t @ local
  val of_bf16_bits_in : scope @ local -> Client.t ->
    (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local -> t @ local
  val retain_in : scope @ local -> t @ local -> t @ local
  (** Retain an independent owner until the given scope ends. *)
end

module Builder : sig
  type t
  val create : string -> t
end

module Op : sig
  type t
  val parameter : Builder.t -> index:int -> ?name:string -> Shape.t -> t
  (** Parameter indices must be contiguous starting at zero. *)

  val constant : Builder.t -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t @ local -> t
  (** Copies the array into the computation. *)

  val constant_bf16_bits : Builder.t ->
    (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Genarray.t @ local -> t
  val scalar_pred : Builder.t -> bool -> t
  val scalar_f32 : Builder.t -> float @ local -> t
  val scalar_f64 : Builder.t -> float @ local -> t
  val scalar_s32 : Builder.t -> int32 @ local -> t
  val scalar_s64 : Builder.t -> int64 @ local -> t
  val shape : t -> Shape.t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val min : t -> t -> t
  val max : t -> t -> t
  val pow : t -> t -> t
  (** Elementwise arithmetic accepts equal shapes or a scalar operand. *)

  val dot : t -> t -> t
  (** XLA Dot for vectors and matrices. *)

  val matmul : t -> t -> t
  (** Multiply the last two dimensions as matrices. Leading batch dimensions
      align from the right and must match or have size one. A vector acts as a
      row on the left or a column on the right, with that extra dimension
      removed from the result. Two vectors give a scalar. *)

  val eq : t -> t -> t
  val ne : t -> t -> t
  val lt : t -> t -> t
  val le : t -> t -> t
  val gt : t -> t -> t
  val ge : t -> t -> t
  (** Elementwise comparisons return [Pred] arrays. *)

  val bit_and : t -> t -> t
  val bit_or : t -> t -> t
  val bit_xor : t -> t -> t
  val bit_not : t -> t
  (** Logical operations on predicates and bitwise operations on integers. *)

  val select : mask:t -> on_true:t -> on_false:t -> t
  (** Choose between equally shaped values with a predicate mask of the same
      shape or a scalar predicate. *)

  val neg : t -> t
  val exp : t -> t
  val log : t -> t
  val tanh : t -> t
  val sqrt : t -> t
  val abs : t -> t
  val sin : t -> t
  val cos : t -> t
  val expm1 : t -> t
  val log1p : t -> t
  val rsqrt : t -> t
  val erf : t -> t
  val sigmoid : t -> t
  val zeros_like : t -> t
  val ones_like : t -> t
  val slice : ?strides:int array -> t -> starts:int array -> limits:int array -> t
  (** Select a static half-open interval on each axis, taking every [stride]th
      element starting at [start]. Each axis requires
      [0 <= start <= limit <= size] and a positive stride (default one). *)

  val index_select : t -> axis:int -> indices:t -> t
  (** Gather slices in the order given by an [S32] or [S64] vector. Its length
      replaces the selected dimension. Negative axes count from the end.
      XLA clamps out-of-range indices to the nearest valid index. Selecting
      from an empty axis requires an empty index vector. *)

  val index_add : t -> axis:int -> indices:t -> updates:t -> t
  (** Add slices of [updates] to a numeric input along [axis]. The shape and
      element type of [updates] must match [index_select] with the same [S32]
      or [S64] vector. Repeated indices accumulate in unspecified order.
      XLA drops out-of-range updates. Negative axes count from the end. *)

  val concatenate : t array -> axis:int -> t
  (** Join one or more tensors along [axis]. Element types and all other
      dimensions must match. Negative axes count from the end. *)

  val reshape : t -> int array -> t
  val transpose : t -> int array -> t
  (** The array is a permutation of input axes. *)

  val broadcast_in_dim : t -> dims:int array -> axes:int array -> t
  (** [axes.(i)] maps input axis [i] into the output dimensions. *)

  (** {2 Reductions}

      Axes must be distinct. Negative axes count from the end. An empty
      list of axes leaves the input unchanged. Reduced dimensions are
      removed unless [keep_dims] is true, in which case their size is one.
      All reductions preserve the input element type. *)

  val reduce_sum : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_prod : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_min : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_max : ?keep_dims:bool -> t -> axes:int array -> t
  (** Numeric inputs only. On an empty dimension, sum returns zero, product
      returns one, min returns the type's upper bound and max its lower bound. *)

  val reduce_all : ?keep_dims:bool -> t -> axes:int array -> t
  val reduce_any : ?keep_dims:bool -> t -> axes:int array -> t
  (** Predicate inputs only. On an empty dimension, [reduce_all] returns
      true and [reduce_any] returns false. *)

  val reduce_mean : ?keep_dims:bool -> t -> axes:int array -> t
  (** Floating-point mean. Accumulates [F16] and [BF16] in [F32].
      The mean of an empty dimension is NaN. *)

  val softmax : ?axis:int -> t -> t
  val log_softmax : ?axis:int -> t -> t
  (** Normalize floating-point inputs along [axis] (default [-1]) after
      subtracting the maximum. Computations on [F16] and [BF16] use [F32]
      internally. [log_softmax] computes log probabilities directly. *)

  val convert : t -> Element_type.t -> t

  (** {2 Immutable dimensions and axes}

      These operations accept immutable arrays, including stack-allocated
      arguments. Their semantics match the corresponding array operations.
      No reference to the supplied dimensions or axes is retained. *)

  val slice_iarray : ?strides:int iarray @ local -> t ->
    starts:int iarray @ local -> limits:int iarray @ local -> t
  val reshape_iarray : t -> int iarray @ local -> t
  val transpose_iarray : t -> int iarray @ local -> t
  val broadcast_in_dim_iarray : t -> dims:int iarray @ local -> axes:int iarray @ local -> t
  val reduce_sum_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_prod_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_min_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_max_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_all_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_any_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
  val reduce_mean_iarray : ?keep_dims:bool -> t -> axes:int iarray @ local -> t
end

module Computation : sig @@ portable
  type t : value mod portable contended
  type alias = { parameter : int; output : int }
  (** A possible input/output alias. Indices start at zero. Each index can
      appear once, and paired arrays must have identical types and dimensions.
      [build] has one output at index zero. *)

  val build : ?aliases:alias list -> Op.t -> t
  val tuple : ?aliases:alias list -> Op.t array -> t
  (** Builds a computation with one or more array outputs. All roots must share
      a builder. A successful build consumes that builder. The resulting
      computation can be compiled again. Aliases default to the empty list
      and require separate permission at execution time. *)

  val to_hlo_text : t -> string
  (** Unoptimized HLO for inspecting the computation before compilation. *)
end

module Executable : sig @@ portable
  type t : value mod portable contended
  val compile : Client.t -> Computation.t -> t
  val run : t -> Buffer.t array -> Buffer.t array
  (** Arguments are in parameter-index order and must belong to the compiling
      client. Results are in tuple order, or a singleton for [Computation.build].
      Executables and input buffers can be reused across runs. Array elements
      are GC-managed. Use [run_owned], [run_in] or [run_map] for prompt release. *)

  val run_iarray : t -> Buffer.t iarray @ local -> Buffer.t array
  (** As [run], without copying the input array. Accepts stack-allocated arguments. *)

  val run_owned : t -> Buffer.t iarray @ local -> Buffer.t list @ unique
  (** Get independent owners in tuple order. Pattern match on the list to
      borrow, transfer or release the individual outputs. *)

  type argument = Borrow of Buffer.t @@ aliased | Donate of Buffer.t

  val run_donating : t -> argument list @ local unique -> Buffer.t list @ unique
  (** [Donate b] consumes a unique handle, including if execution fails.
      PJRT may reuse the storage for the paired output. Shared, repeated
      and unpaired inputs are protected. [Borrow b] always preserves [b].
      Pattern match on the returned list as for [run_owned]. *)

  val run_in : Buffer.scope @ local -> t -> Buffer.t iarray @ local ->
    Buffer.t iarray @ local
  (** Register every output with the scope. Use [Buffer.retain] to keep
      selected results. Inputs are borrowed for the duration of execution. *)

  val run_map : ?donate_inputs:bool -> t ->
    inputs:(Buffer.scope @ local -> Buffer.t iarray @ local) @ local once ->
    f:(int -> Buffer.t @ local -> 'a) @ local -> 'a iarray
  (** Release scoped inputs as soon as execution finishes. For each output in
      order, call [f] with its index and a borrowed buffer, then release it.
      An exception releases all remaining outputs. [Buffer.retain] can keep an
      independent owner beyond the callback. With [~donate_inputs:true],
      inputs owned by the fresh input scope may be donated after the
      callback returns. Inputs supplied from outside that scope are borrowed. *)
end
