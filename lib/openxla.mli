(** Build and execute OpenXLA computations on a single CPU device.

    Host arrays use C layout. Supported element types are float32, float64,
    int32 and int64, with static shapes of rank at most 16. Native resources
    are managed by the GC; operations retain their builder, and buffers and
    executables retain their client. Builders must not be used concurrently.

    Buffer sizes contribute to the GC's external-memory accounting, but
    finalization is not immediate when a value goes out of scope.

    Compilation, transfers and execution release the OCaml runtime lock.
    Execution waits for completion and never donates input buffers. *)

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
  type t = F32 | F64 | S32 | S64
  val of_kind : ('a, 'b) Bigarray.kind -> t
  (** Raises [Invalid_argument] for unsupported Bigarray kinds. *)

  val to_string : t -> string
end

module Shape : sig
  type t
  val create : Element_type.t -> int array -> t
  val element_type : t -> Element_type.t
  val dims : t -> int array
  (** Returns a copy. Scalars have dimensions [[||]]. *)

  val rank : t -> int
  val num_elements : t -> int
  val to_string : t -> string
end

module Client : sig
  type t
  val cpu : unit -> t
  val device_count : t -> int
  (** Number of addressable devices. The current API uses the first device. *)
end

module Buffer : sig
  type t
  val of_bigarray : Client.t -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t -> t
  (** Copies host data; the host array can be mutated after this call returns. *)

  val to_bigarray : t -> kind:('a, 'b) Bigarray.kind ->
    ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t
  (** Returns a fresh C-layout array. The kind must match the buffer's type. *)

  val shape : t -> Shape.t
end

module Builder : sig
  type t
  val create : string -> t
end

module Op : sig
  type t
  val parameter : Builder.t -> index:int -> ?name:string -> Shape.t -> t
  (** Parameter indices must be contiguous starting at zero. *)

  val constant : Builder.t -> ('a, 'b, Bigarray.c_layout) Bigarray.Genarray.t -> t
  (** Copies the array into the computation. *)

  val scalar_f32 : Builder.t -> float -> t
  val scalar_f64 : Builder.t -> float -> t
  val scalar_s32 : Builder.t -> int32 -> t
  val scalar_s64 : Builder.t -> int64 -> t
  val shape : t -> Shape.t
  val add : t -> t -> t
  val sub : t -> t -> t
  val mul : t -> t -> t
  val div : t -> t -> t
  val min : t -> t -> t
  val max : t -> t -> t
  (** Elementwise arithmetic accepts equal shapes or a scalar operand. *)

  val dot : t -> t -> t
  (** XLA dot product: vectors and matrices; use transpose explicitly as needed. *)

  val neg : t -> t
  val exp : t -> t
  val log : t -> t
  val tanh : t -> t
  val sqrt : t -> t
  val abs : t -> t
  val reshape : t -> int array -> t
  val transpose : t -> int array -> t
  (** The array is a permutation of input axes. *)

  val broadcast_in_dim : t -> dims:int array -> axes:int array -> t
  (** [axes.(i)] maps input axis [i] into the output dimensions. *)

  val reduce_sum : t -> axes:int array -> t
  (** Reduces and removes the named dimensions. *)

  val convert : t -> Element_type.t -> t
end

module Computation : sig
  type t
  val build : Op.t -> t
  val tuple : Op.t array -> t
  (** Builds a computation with one or more array outputs. All roots must share
      a builder. A successful build consumes that builder; create a new builder
      for another computation. The resulting computation can be compiled again. *)
end

module Executable : sig
  type t
  val compile : Client.t -> Computation.t -> t
  val run : t -> Buffer.t array -> Buffer.t array
  (** Arguments are in parameter-index order and must belong to the compiling
      client. Results are in tuple order, or a singleton for [Computation.build].
      Executables and input buffers can be reused across runs. *)
end
