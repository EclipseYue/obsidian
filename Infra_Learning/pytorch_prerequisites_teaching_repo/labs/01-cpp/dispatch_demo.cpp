#include <functional>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

enum class DeviceType {
    CPU,
    CUDA,
};

struct Tensor {
    DeviceType device;
    float value;
};

class ResourceGuard {
public:
    explicit ResourceGuard(std::string name) : name_(std::move(name)) {
        std::cout << "[acquire] " << name_ << "\n";
    }

    ~ResourceGuard() {
        std::cout << "[release] " << name_ << "\n";
    }

private:
    std::string name_;
};

using KernelFn = std::function<Tensor(const Tensor&, const Tensor&)>;

class Dispatcher {
public:
    void register_kernel(DeviceType device, KernelFn fn) {
        kernels_[device] = std::move(fn);
    }

    Tensor call(const Tensor& a, const Tensor& b) const {
        auto it = kernels_.find(a.device);
        if (it == kernels_.end()) {
            throw std::runtime_error("no kernel registered for device");
        }
        return it->second(a, b);
    }

private:
    std::unordered_map<DeviceType, KernelFn> kernels_;
};

Tensor cpu_add(const Tensor& a, const Tensor& b) {
    ResourceGuard guard("cpu add temporary resource");
    return Tensor{DeviceType::CPU, a.value + b.value};
}

Tensor cuda_add(const Tensor& a, const Tensor& b) {
    ResourceGuard guard("cuda stream guard");
    return Tensor{DeviceType::CUDA, a.value + b.value};
}

Tensor run_add(const Dispatcher& dispatcher, const Tensor& a, const Tensor& b) {
    if (a.device != b.device) {
        throw std::runtime_error("device mismatch");
    }
    return dispatcher.call(a, b);
}

int main() {
    auto dispatcher = std::make_unique<Dispatcher>();
    dispatcher->register_kernel(DeviceType::CPU, cpu_add);
    dispatcher->register_kernel(DeviceType::CUDA, cuda_add);

    Tensor x{DeviceType::CPU, 3.0f};
    Tensor y{DeviceType::CPU, 4.0f};
    Tensor out = run_add(*dispatcher, x, y);

    std::cout << "result = " << out.value << "\n";
    return 0;
}
