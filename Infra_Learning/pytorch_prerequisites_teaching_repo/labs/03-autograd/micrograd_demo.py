class Value:
    def __init__(self, data, parents=(), op=""):
        self.data = data
        self.grad = 0.0
        self.parents = set(parents)
        self.op = op
        self._backward = lambda: None

    def __add__(self, other):
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build(node):
            if node in visited:
                return
            visited.add(node)
            for parent in node.parents:
                build(parent)
            topo.append(node)

        build(self)
        self.grad = 1.0

        for node in reversed(topo):
            node._backward()


if __name__ == "__main__":
    a = Value(2.0)
    b = Value(3.0)
    c = Value(4.0)
    d = (a * b) + c
    out = d * a
    out.backward()

    print("out =", out.data)
    print("grad_a =", a.grad)
    print("grad_b =", b.grad)
    print("grad_c =", c.grad)
