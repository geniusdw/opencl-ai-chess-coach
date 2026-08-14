/*
 * evaluate.cl
 * ===========
 * The OpenCL kernels that run the board-evaluation neural network on the GPU.
 *
 * The network is three dense (fully connected) layers:
 *     input(776) -> hidden1(256) ReLU -> hidden2(32) ReLU -> output(1) -> squash
 *
 * All three layers are the same maths, so we only need two kernels
 * (one with ReLU, one without) plus a tiny kernel for the final squash.
 *
 * MEMORY LAYOUT - read this before changing anything:
 *     inputs   is  [batch_size][in_size]     row-major, one board per row
 *     weights  is  [out_size][in_size]       row-major, one neuron per row
 *     biases   is  [out_size]
 *     outputs  is  [batch_size][out_size]    row-major
 *
 * PARALLEL PLAN:
 *     global id 0  ->  which board in the batch we are working on
 *     global id 1  ->  which output neuron we are working on
 * So one work-item computes exactly one number of the output matrix.
 * When we score 30 legal moves at once, the card runs 30 * 256 = 7680
 * dot products side by side instead of one after another.
 */


/* ------------------------------------------------------------------ */
/* Layer with a ReLU activation. Used for hidden layer 1 and 2.         */
/* ------------------------------------------------------------------ */
__kernel void dense_relu(
    __global const float *inputs,
    __global const float *weights,
    __global const float *biases,
    __global float *outputs,
    const int in_size,
    const int out_size)
{
    int board_index  = get_global_id(0);
    int neuron_index = get_global_id(1);

    /* The driver may launch more work-items than we asked for. Ignore extras. */
    if (neuron_index >= out_size) {
        return;
    }

    int input_start  = board_index  * in_size;
    int weight_start = neuron_index * in_size;

    float total = biases[neuron_index];
    for (int i = 0; i < in_size; i++) {
        total += inputs[input_start + i] * weights[weight_start + i];
    }

    /* ReLU: keep positive numbers, replace negative numbers with zero. */
    if (total < 0.0f) {
        total = 0.0f;
    }

    outputs[board_index * out_size + neuron_index] = total;
}


/* ------------------------------------------------------------------ */
/* Layer with no activation. Used for the final output layer.           */
/* ------------------------------------------------------------------ */
__kernel void dense_linear(
    __global const float *inputs,
    __global const float *weights,
    __global const float *biases,
    __global float *outputs,
    const int in_size,
    const int out_size)
{
    int board_index  = get_global_id(0);
    int neuron_index = get_global_id(1);

    if (neuron_index >= out_size) {
        return;
    }

    int input_start  = board_index  * in_size;
    int weight_start = neuron_index * in_size;

    float total = biases[neuron_index];
    for (int i = 0; i < in_size; i++) {
        total += inputs[input_start + i] * weights[weight_start + i];
    }

    outputs[board_index * out_size + neuron_index] = total;
}


/* ------------------------------------------------------------------ */
/* Turn the raw network number into a centipawn score.                  */
/*     score = tanh(raw / tanh_scale) * output_scale                    */
/* One work-item per board.                                             */
/* ------------------------------------------------------------------ */
__kernel void squash_to_centipawns(
    __global const float *raw_values,
    __global float *centipawns,
    const float tanh_scale,
    const float output_scale)
{
    int board_index = get_global_id(0);
    float raw = raw_values[board_index];
    centipawns[board_index] = tanh(raw / tanh_scale) * output_scale;
}
