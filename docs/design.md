# Design notes

Short notes on why things are built the way they are.

- **One flat buffer, row-major.** A tensor stores its numbers in one flat vector plus a shape. Real memory is a line of bytes too, so the simulator can move data the way DMA does. Rows and columns only exist through `position(row, col)`.
- **Three typed vectors, only one filled.** `f32_`, `i8_` and `i32_` keep each element in its real C++ type. The two empty vectors cost almost nothing.
- **int8 in, int32 out.** One int8 × int8 product can reach 16,384, so `matvec_i8` keeps the running sum in int32. That's how NPUs do it.
- **Validate once.** The constructor rejects an empty shape or a 0 dimension, so every Tensor that exists is valid.
- **Checked access.** Every element access checks the dtype first, then the position, and throws with the actual numbers in the message.
- **Exceptions by kind.** `invalid_argument` for bad input, `logic_error` for the wrong tool (like the float accessor on an int8 tensor), `out_of_range` for a bad index.
- **Const-correct.** Read-only functions take `const Tensor&`, and every accessor has a read-only twin, so the compiler enforces who can write.
- **Golden model first.** The simple version of every operation is written and tested before any faster one. Everything faster has to match it.
