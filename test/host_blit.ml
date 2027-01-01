open! Core
open! Ox
open! Expect_test_helpers_core
open Stdlib.Bigarray
open Openxla

let%expect_test "download into a slice and reuse the same destination" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let storage = Array1.of_array int32 c_layout [| -1l; 0l; 0l; -1l |] in
  let dst = genarray_of_array1 (Array1.sub storage 1 2) in
  let print () = print_s [%sexp (Array.init 4 ~f:(fun i -> storage.{i}) : int32 array)] in
  let read values =
    let src = Array1.of_array int32 c_layout values |> genarray_of_array1 in
    Buffer.with_release (Buffer.of_bigarray client src) (fun buffer ->
      Buffer.blit_to_bigarray buffer ~dst);
    print ()
  in
  read [| 7l; 42l |];
  [%expect {| (-1 7 42 -1) |}];
  read [| 19l; 3l |];
  [%expect {| (-1 19 3 -1) |}];
  require_does_raise (fun () -> read [| 55l |]);
  [%expect
    {| (Invalid_argument "Openxla: destination shape or kind does not match buffer") |}];
  print ();
  [%expect {| (-1 19 3 -1) |}]
;;

let%expect_test "BF16 bits are distinct from U16 even though the storage matches" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let src =
    Array1.of_array int16_unsigned c_layout [| 0x8000; 0x7fc3 |] |> genarray_of_array1
  in
  let copy = Array1.create int16_unsigned c_layout 2 in
  let dst = genarray_of_array1 copy in
  let buffer = Buffer.of_bf16_bits client src in
  require_does_raise (fun () -> Buffer.blit_to_bigarray buffer ~dst);
  [%expect
    {| (Invalid_argument "Openxla: destination shape or kind does not match buffer") |}];
  Buffer.blit_to_bf16_bits buffer ~dst;
  printf "%04x %04x\n" copy.{0} copy.{1};
  [%expect {| 8000 7fc3 |}]
;;

let%expect_test "reservation targets a specific local device and consumes a slice" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpus ~count:2 in
  let source = Array1.of_array int32 c_layout [| -1l; 8l; 13l; -1l |] in
  let view = Array1.sub source 1 2 |> genarray_of_array1 in
  let reserve () : Buffer.upload @ unique =
    Buffer.reserve_upload ~device:1 client (Shape.create_iarray S32 [: 2 :])
  in
  Buffer.cancel_upload (reserve ());
  let buffer = Buffer.upload (reserve ()) view in
  Genarray.fill view 0l;
  let retained = Buffer.retain (borrow_ buffer) in
  Buffer.release buffer;
  Buffer.with_release retained (fun b ->
    let result = Buffer.to_bigarray b ~kind:int32 |> array1_of_genarray in
    let device = Buffer.device b in
    let values = Array.init 2 ~f:(fun i -> result.{i}) in
    print_s [%message (device : int) (values : int32 array)]);
  [%expect {| ((device 1) (values (8 13))) |}];
  require_does_raise (fun () ->
    Buffer.release (Buffer.upload (reserve ()) (reshape view [| 1; 2 |])));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Source shape or kind does not match the reserved upload\")") |}];
  require_does_raise (fun () ->
    Buffer.release (Buffer.upload (reserve ()) (Genarray.create float32 c_layout [| 2 |])));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Source shape or kind does not match the reserved upload\")") |}];
  require_does_raise (fun () ->
    Buffer.cancel_upload
      (Buffer.reserve_upload ~device:2 client (Shape.create_iarray S32 [: 1 :])));
  [%expect {| ("Openxla.Error(\"INVALID_ARGUMENT: Local device index out of range\")") |}]
;;

let%expect_test "reserved scalar, empty array and raw BF16 bits" =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let reserve kind dims : Buffer.upload @ unique =
    Buffer.reserve_upload client (Shape.create_iarray kind dims)
  in
  let scalar = Genarray.create int64 c_layout [||] in
  Genarray.set scalar [||] 9007199254740993L;
  Buffer.with_release
    (Buffer.upload (reserve S64 [::]) scalar)
    (fun b ->
      let result = Genarray.get (Buffer.to_bigarray b ~kind:int64) [||] in
      print_s [%sexp (result : int64)]);
  [%expect {| 9007199254740993 |}];
  let empty = Genarray.create float32 c_layout [| 0; 3 |] in
  Buffer.with_release
    (Buffer.upload (reserve F32 [: 0; 3 :]) empty)
    (fun b ->
      print_s [%sexp (Genarray.dims (Buffer.to_bigarray b ~kind:float32) : int array)]);
  [%expect {| (0 3) |}];
  let bits =
    Array1.of_array int16_unsigned c_layout [| 0x8000; 0x7fc3 |] |> genarray_of_array1
  in
  require_does_raise (fun () ->
    Buffer.release (Buffer.upload (reserve BF16 [: 2 :]) bits));
  [%expect
    {| ("Openxla.Error(\"INVALID_ARGUMENT: Source shape or kind does not match the reserved upload\")") |}];
  Buffer.with_release
    (Buffer.upload_bf16_bits (reserve BF16 [: 2 :]) bits)
    (fun b ->
      Genarray.fill bits 0;
      let result = Buffer.to_bf16_bits b |> array1_of_genarray in
      printf "%04x %04x\n" result.{0} result.{1});
  [%expect {| 8000 7fc3 |}]
;;

let%expect_test "an invalid predicate is rejected before enqueue and a fresh upload works"
  =
  Backend.load "../native/libopenxla.so";
  let client = Client.cpu () in
  let reserve () : Buffer.upload @ unique =
    Buffer.reserve_upload client (Shape.create_iarray Pred [: 2 :])
  in
  let chars = Array1.of_array char c_layout [| '\000'; '\002' |] in
  let source = genarray_of_array1 chars in
  require_does_raise (fun () -> Buffer.release (Buffer.upload (reserve ()) source));
  [%expect {| (Invalid_argument "Openxla: predicates must be bytes 0 or 1") |}];
  chars.{1} <- '\001';
  Buffer.with_release
    (Buffer.upload (reserve ()) source)
    (fun b ->
      Genarray.fill source '\000';
      let values = Buffer.to_bigarray b ~kind:char |> array1_of_genarray in
      print_s [%sexp (Array.init 2 ~f:(fun i -> Char.to_int values.{i}) : int array)]);
  [%expect {| (0 1) |}]
;;

let%expect_test "an unfilled reservation keeps its client alive" =
  Backend.load "../native/libopenxla.so";
  let make () : Buffer.upload @ unique =
    Buffer.reserve_upload (Client.cpu ()) (Shape.create_iarray S32 [::])
  in
  let pending = make () in
  Stdlib.Gc.compact ();
  let scalar = Genarray.create int32 c_layout [||] in
  Genarray.set scalar [||] 42l;
  Buffer.with_release (Buffer.upload pending scalar) (fun b ->
    print_s [%sexp (Genarray.get (Buffer.to_bigarray b ~kind:int32) [||] : int32)]);
  [%expect {| 42 |}]
;;
