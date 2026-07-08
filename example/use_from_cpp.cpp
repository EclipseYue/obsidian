#include "c_bindings.h"

#include <iostream>

int main() {
    int values[] = {5, 6, 7};
    int total = 0;

    std::cout << "version: " << example_version() << '\n';
    std::cout << "add: " << example_add(20, 22) << '\n';

    if (example_sum_array(values, 3, &total) == 0) {
        std::cout << "sum: " << total << '\n';
    }

    example_calculator *calculator = example_calculator_create(100);
    if (calculator == nullptr) {
        return 1;
    }

    std::cout << "calculator: " << example_calculator_add(calculator, 23) << '\n';
    example_calculator_destroy(calculator);

    return 0;
}
