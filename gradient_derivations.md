# Gradient Derivations

These are the hand-derived gradients behind every operation in `micrograd/engine.py`.
Each derivation starts from first principles and ends with the exact line of Python that implements it.

---

## The chain rule — the only rule that matters

Backpropagation is the chain rule applied repeatedly.

If a scalar loss $L$ depends on some intermediate value $z$, and $z$ depends on $x$, then:

$$\frac{\partial L}{\partial x} = \frac{\partial L}{\partial z} \cdot \frac{\partial z}{\partial x}$$

In the code, `out.grad` holds $\partial L / \partial z$ (contributed by the layer above), and each `_backward()` function computes $\partial z / \partial x$ and writes:

```python
x.grad += (∂z/∂x) * out.grad
```

The `+=` is critical: if `x` feeds into multiple operations, its gradient accumulates — each path through the graph contributes independently.

---

## Addition:  $z = a + b$

$$\frac{\partial z}{\partial a} = 1 \qquad \frac{\partial z}{\partial b} = 1$$

**Derivation**: $z = a + b$. Holding $b$ fixed, a unit increase in $a$ produces a unit increase in $z$. Symmetrically for $b$.

**Chain rule application**:

$$\frac{\partial L}{\partial a} += 1 \cdot \frac{\partial L}{\partial z} \qquad \frac{\partial L}{\partial b} += 1 \cdot \frac{\partial L}{\partial z}$$

```python
self.grad += out.grad
other.grad += out.grad
```

Addition is a *gradient distributor*: it copies the upstream gradient to both inputs unchanged.

---

## Multiplication:  $z = a \cdot b$

$$\frac{\partial z}{\partial a} = b \qquad \frac{\partial z}{\partial b} = a$$

**Derivation**: $\partial(ab)/\partial a = b$ by the constant-factor rule (hold $b$ fixed). Symmetric for $b$.

```python
self.grad  += other.data * out.grad   # ∂z/∂a = b
other.grad += self.data  * out.grad   # ∂z/∂b = a
```

Multiplication is a *gradient switcher*: the gradient of each operand is scaled by the *other* operand's value.

---

## Power:  $z = x^n$  (constant $n$)

$$\frac{\partial z}{\partial x} = n \cdot x^{n-1}$$

**Derivation**: This is the standard power rule from calculus.  
Proof sketch: expand $(x+\epsilon)^n$ by the binomial theorem — the leading term is $n x^{n-1} \epsilon$, all higher-order terms vanish in the limit.

```python
self.grad += exponent * (self.data ** (exponent - 1)) * out.grad
```

This covers division (via $x^{-1}$), square roots ($x^{0.5}$), and all polynomials.

---

## Exponential:  $z = e^x$

$$\frac{\partial z}{\partial x} = e^x = z$$

**Derivation**: The exponential is its own derivative — the defining property of $e$.  
Formally: the limit definition of the derivative of $e^x$ gives $\lim_{\epsilon \to 0}(e^{x+\epsilon} - e^x)/\epsilon = e^x \lim_{\epsilon \to 0}(e^\epsilon - 1)/\epsilon = e^x \cdot 1$.

```python
self.grad += out.data * out.grad   # out.data = e^x already computed
```

We reuse `out.data` — no second call to `math.exp`.

---

## Natural logarithm:  $z = \ln x$

$$\frac{\partial z}{\partial x} = \frac{1}{x}$$

**Derivation**: $\ln x$ is the inverse of $e^x$. Using the inverse-function theorem:  
if $y = \ln x$ then $x = e^y$, so $dx/dy = e^y = x$, therefore $dy/dx = 1/x$.

```python
self.grad += (1.0 / self.data) * out.grad
```

---

## Hyperbolic tangent:  $z = \tanh(x)$

$$\frac{\partial z}{\partial x} = 1 - \tanh^2(x) = \text{sech}^2(x)$$

**Derivation**: Write $\tanh(x) = (e^x - e^{-x})/(e^x + e^{-x})$. Apply the quotient rule:

$$\frac{d}{dx}\left[\frac{u}{v}\right] = \frac{u'v - uv'}{v^2}$$

with $u = e^x - e^{-x}$, $v = e^x + e^{-x}$:

$$u' = e^x + e^{-x} = v, \qquad v' = e^x - e^{-x} = u$$

$$\frac{d\tanh}{dx} = \frac{v \cdot v - u \cdot u}{v^2} = \frac{v^2 - u^2}{v^2} = 1 - \left(\frac{u}{v}\right)^2 = 1 - \tanh^2(x)$$

We have $\tanh(x)$ already stored as $t$ = `out.data`, so:

```python
self.grad += (1.0 - t * t) * out.grad
```

This is why tanh is numerically convenient: the backward pass only needs the *output*, not the input.

---

## ReLU (Rectified Linear Unit):  $z = \max(0, x)$

$$\frac{\partial z}{\partial x} = \begin{cases} 1 & x > 0 \\ 0 & x < 0 \end{cases}$$

**Derivation**: ReLU is piecewise linear. For $x > 0$, it's the identity $z = x$, so $dz/dx = 1$. For $x < 0$, it's the constant 0, so $dz/dx = 0$. At $x = 0$ the function is not differentiable; we choose the *subgradient* 0 by convention (this is standard in every major ML framework).

```python
self.grad += (1.0 if out.data > 0 else 0.0) * out.grad
```

ReLU is a *gradient gate*: it either passes the gradient through unchanged ($x > 0$) or kills it entirely ($x \leq 0$). This is why dead ReLU neurons (stuck in the $x < 0$ regime) receive zero gradient and never update — they need careful initialisation.

---

## Sigmoid:  $z = \sigma(x) = \frac{1}{1 + e^{-x}}$

$$\frac{\partial z}{\partial x} = \sigma(x)\,(1 - \sigma(x))$$

**Derivation**: Rewrite as $z = (1 + e^{-x})^{-1}$.  
Apply chain rule with the power rule and the exponential rule:

$$\frac{dz}{dx} = -1 \cdot (1 + e^{-x})^{-2} \cdot (-e^{-x}) = \frac{e^{-x}}{(1+e^{-x})^2}$$

Now manipulate: multiply numerator and denominator by $e^{x}$:

$$= \frac{1}{1+e^{-x}} \cdot \frac{e^{-x}}{1+e^{-x}} = \sigma(x) \cdot \frac{1 - \sigma(x) + \sigma(x) - 1}{1} $$

Simpler: note $1 - \sigma(x) = \frac{e^{-x}}{1+e^{-x}}$, so:

$$\frac{dz}{dx} = \sigma(x)(1 - \sigma(x))$$

```python
self.grad += s * (1.0 - s) * out.grad   # s = σ(x), already computed
```

---

## Why backprop is O(n), not O(n²)

A naive way to compute all $n$ gradients would be to perturb each weight independently and measure the output change — $n$ forward passes. That is *numerical differentiation* and costs $O(n)$ forward passes.

Backprop does it in **one forward pass + one backward pass**, regardless of $n$, because:

1. The forward pass stores all intermediate values.
2. The backward pass visits each node exactly once in reverse topological order.
3. At each node, the local gradient is $O(1)$ to compute, and the chain-rule multiplication is $O(1)$.

The total work is $O(|\text{nodes}| + |\text{edges}|)$ — the same asymptotic cost as a single forward pass. This is why training large networks (billions of parameters) is computationally feasible.

---

## The topological sort

The backward pass must visit nodes in an order such that when we process node $v$, every node that *uses* $v$ has already been processed (i.e., has already contributed its gradient back to $v$).

This is a reverse topological order on the computation graph. The implementation:

```python
def build_topo(v):
    if v not in visited:
        visited.add(v)
        for child in v._prev:   # recurse into inputs first
            build_topo(child)
        topo.append(v)          # append AFTER children → post-order = topological
```

Then `reversed(topo)` gives us the nodes from output back to inputs — the correct backward order.

---

## Gradient accumulation and the `+=`

When a `Value` is used in multiple places (e.g., a weight shared across time steps, or simply `z = x * x` where `x` appears twice), the total gradient with respect to that value is the **sum** of gradients from every path through which it contributes to the loss.

This follows directly from the multivariate chain rule:

$$\frac{\partial L}{\partial x} = \sum_{k} \frac{\partial L}{\partial z_k} \cdot \frac{\partial z_k}{\partial x}$$

The `+=` in every `_backward()` function implements this accumulation correctly.

A simple test:

```python
a = Value(3.0)
z = a * a          # z = a², dz/da = 2a = 6
z.backward()
assert a.grad == 6.0   # both paths contribute +3
```
