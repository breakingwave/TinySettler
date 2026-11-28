// Compiled after the exact rules and observation encoder used by the PPO evaluator.
static Board island;
static State match;
static unsigned char mask[332];
static float input[884];
static float weights[512*884+512 + 512*512+512 + 332*512+332];
static float logits[332];
extern "C" float browser_tanh(float x);

#define API extern "C" __attribute__((visibility("default")))
API Board* board_ptr() { return &island; }
API State* state_ptr() { return &match; }
API float* weights_ptr() { return weights; }
API float* logits_ptr() { return logits; }
API unsigned char* legal_mask() {
    masks(1, &island, &match, mask);
    return mask;
}
API int winning_seat() { return winner(match); }
API void play(int action, int outcome) { step(island, match, action, outcome); }
API float* encoded() {
    int index = 0, seat = match.actor;
    observations(1, &island, &match, &index, &seat, input);
    return input;
}

static const float* dense(const float* params, const float* x, int inputs,
                          float* y, int outputs, bool activate) {
    const float* bias = params + inputs * outputs;
    for (int row = 0; row < outputs; ++row) {
        // Four independent sums also limit error growth in the long dot products.
        float a=0, b=0, c=0, d=0;
        for (int j = 0; j < inputs; j += 4) {
            a += params[j] * x[j]; b += params[j+1] * x[j+1];
            c += params[j+2] * x[j+2]; d += params[j+3] * x[j+3];
        }
        float value = (a+b)+(c+d)+bias[row];
        y[row] = activate ? browser_tanh(value) : value;
        params += inputs;
    }
    return bias + outputs;
}

API int policy_action() {
    float first[512], second[512];
    const float* next = dense(weights, encoded(), 884, first, 512, true);
    next = dense(next, first, 512, second, 512, true);
    dense(next, second, 512, logits, 332, false);
    legal_mask();
    int best = -1;
    for (int i = 0; i < 332; ++i)
        if (mask[i] && (best < 0 || logits[i] > logits[best])) best = i;
    return best;
}
