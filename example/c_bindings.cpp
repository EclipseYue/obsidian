#include "c_bindings.h"

#include <numeric>
#include <vector>

class Calculator {
public:
    explicit Calculator(int initial_value) : value_(initial_value) {}

    int add(int value) {
        value_ += value;
        return value_;
    }

private:
    int value_;
};

struct example_calculator {
    Calculator impl;
};

example_calculator *example_calculator_create(int initial_value) {
    try {
        return new example_calculator{Calculator(initial_value)};
    } catch (...) {
        return nullptr;
    }
}

void example_calculator_destroy(example_calculator *calculator) {
    delete calculator;
}

int example_add(int left, int right) {
    return left + right;
}

int example_calculator_add(example_calculator *calculator, int value) {
    if (calculator == nullptr) {
        return 0;
    }

    return calculator->impl.add(value);
}

int example_sum_array(const int *values, size_t length, int *result) {
    if (values == nullptr || result == nullptr) {
        return -1;
    }

    std::vector<int> numbers(values, values + length);
    *result = std::accumulate(numbers.begin(), numbers.end(), 0);
    return 0;
}

const char *example_version(void) {
    return "example-c-bindings 0.1.0";
}
