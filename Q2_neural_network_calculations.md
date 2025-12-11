# Neural Network Forward and Backward Pass - Manual Calculations

## Given Information
- **Input**: [X1, X2] = [1, 0]
- **Label**: Y = 1
- **Weights**: [W1, W2, W3] = [0.5, -0.5, 0.5]
- **Learning Rate**: lr = 0.1
- **Hidden Layer Activation**: Sigmoid
- **Output Layer Activation**: Identity
- **Loss Function**: Mean Squared Error (MSE)

---

## Step 1: Forward Pass (Initial)

### 1.1 Hidden Layer Input
\[
z_h = W1 \cdot x1 + W2 \cdot x2
\]
\[
z_h = 0.5 \cdot 1 + (-0.5) \cdot 0 = 0.5 + 0 = 0.5
\]

### 1.2 Hidden Layer Output (Sigmoid Activation)
\[
h = \sigma(z_h) = \frac{1}{1 + e^{-z_h}} = \frac{1}{1 + e^{-0.5}}
\]

Calculating \( e^{-0.5} \):
\[
e^{-0.5} \approx 0.6065
\]

Therefore:
\[
h = \frac{1}{1 + 0.6065} = \frac{1}{1.6065} \approx 0.6225
\]

### 1.3 Output Layer Input
\[
z_o = W3 \cdot h = 0.5 \cdot 0.6225 = 0.3113
\]

### 1.4 Output (Identity Activation)
\[
y_{pred} = z_o = 0.3113
\]

**Forward Pass Result**: \( y_{pred} = 0.3113 \)

---

## Step 2: Calculate Loss (MSE)

\[
L = (y_{pred} - y_{true})^2 = (0.3113 - 1)^2 = (-0.6887)^2 = 0.4743
\]

**Loss**: \( L = 0.4743 \)

---

## Step 3: Backpropagation (Compute Gradients)

### 3.1 Gradient of Loss w.r.t. Output
\[
\frac{\partial L}{\partial y_{pred}} = 2(y_{pred} - y_{true}) = 2(0.3113 - 1) = 2(-0.6887) = -1.3774
\]

### 3.2 Gradient of Loss w.r.t. Output Layer Input (z_o)
Since the output layer uses Identity activation:
\[
\frac{\partial L}{\partial z_o} = \frac{\partial L}{\partial y_{pred}} = -1.3774
\]

### 3.3 Gradient of Loss w.r.t. W3
\[
\frac{\partial L}{\partial W3} = \frac{\partial L}{\partial z_o} \cdot \frac{\partial z_o}{\partial W3} = \frac{\partial L}{\partial z_o} \cdot h
\]
\[
\frac{\partial L}{\partial W3} = -1.3774 \cdot 0.6225 = -0.8573
\]

### 3.4 Gradient of Loss w.r.t. Hidden Layer Output (h)
\[
\frac{\partial L}{\partial h} = \frac{\partial L}{\partial z_o} \cdot \frac{\partial z_o}{\partial h} = \frac{\partial L}{\partial z_o} \cdot W3
\]
\[
\frac{\partial L}{\partial h} = -1.3774 \cdot 0.5 = -0.6887
\]

### 3.5 Gradient of Loss w.r.t. Hidden Layer Input (z_h)
The derivative of sigmoid function: \( \sigma'(z) = \sigma(z)(1 - \sigma(z)) \)
\[
\frac{\partial h}{\partial z_h} = h(1 - h) = 0.6225 \cdot (1 - 0.6225) = 0.6225 \cdot 0.3775 = 0.2349
\]

Therefore:
\[
\frac{\partial L}{\partial z_h} = \frac{\partial L}{\partial h} \cdot \frac{\partial h}{\partial z_h} = -0.6887 \cdot 0.2349 = -0.1618
\]

### 3.6 Gradient of Loss w.r.t. W1
\[
\frac{\partial L}{\partial W1} = \frac{\partial L}{\partial z_h} \cdot \frac{\partial z_h}{\partial W1} = \frac{\partial L}{\partial z_h} \cdot x1
\]
\[
\frac{\partial L}{\partial W1} = -0.1618 \cdot 1 = -0.1618
\]

### 3.7 Gradient of Loss w.r.t. W2
\[
\frac{\partial L}{\partial W2} = \frac{\partial L}{\partial z_h} \cdot \frac{\partial z_h}{\partial W2} = \frac{\partial L}{\partial z_h} \cdot x2
\]
\[
\frac{\partial L}{\partial W2} = -0.1618 \cdot 0 = 0
\]

**Gradients Summary**:
- \( \frac{\partial L}{\partial W1} = -0.1618 \)
- \( \frac{\partial L}{\partial W2} = 0 \)
- \( \frac{\partial L}{\partial W3} = -0.8573 \)

---

## Step 4: Update Weights (Gradient Descent)

\[
W_{new} = W_{old} - lr \cdot \frac{\partial L}{\partial W}
\]

### 4.1 Update W1
\[
W1_{new} = W1_{old} - lr \cdot \frac{\partial L}{\partial W1} = 0.5 - 0.1 \cdot (-0.1618) = 0.5 + 0.0162 = 0.5162
\]

### 4.2 Update W2
\[
W2_{new} = W2_{old} - lr \cdot \frac{\partial L}{\partial W2} = -0.5 - 0.1 \cdot 0 = -0.5
\]

### 4.3 Update W3
\[
W3_{new} = W3_{old} - lr \cdot \frac{\partial L}{\partial W3} = 0.5 - 0.1 \cdot (-0.8573) = 0.5 + 0.0857 = 0.5857
\]

**Updated Weights**:
- \( W1_{new} = 0.5162 \)
- \( W2_{new} = -0.5 \)
- \( W3_{new} = 0.5857 \)

---

## Step 5: Forward Pass (After Weight Update)

### 5.1 Hidden Layer Input
\[
z_h = W1_{new} \cdot x1 + W2_{new} \cdot x2 = 0.5162 \cdot 1 + (-0.5) \cdot 0 = 0.5162
\]

### 5.2 Hidden Layer Output (Sigmoid Activation)
\[
h = \sigma(z_h) = \frac{1}{1 + e^{-0.5162}}
\]

Calculating \( e^{-0.5162} \):
\[
e^{-0.5162} \approx 0.5966
\]

Therefore:
\[
h = \frac{1}{1 + 0.5966} = \frac{1}{1.5966} \approx 0.6263
\]

### 5.3 Output Layer Input
\[
z_o = W3_{new} \cdot h = 0.5857 \cdot 0.6263 = 0.3668
\]

### 5.4 Output (Identity Activation)
\[
y_{pred} = z_o = 0.3668
\]

**Forward Pass Result (After Update)**: \( y_{pred} = 0.3668 \)

### 5.5 Calculate New Loss
\[
L_{new} = (y_{pred} - y_{true})^2 = (0.3668 - 1)^2 = (-0.6332)^2 = 0.4009
\]

**New Loss**: \( L_{new} = 0.4009 \)

---

## Summary and Analysis

### Comparison

| Metric | Before Update | After Update | Improvement |
|--------|---------------|--------------|-------------|
| Output (y_pred) | 0.3113 | 0.3668 | +0.0555 (closer to 1) |
| Loss | 0.4743 | 0.4009 | -0.0734 (decreased) |

### Analysis

1. **Output Improvement**: The predicted output increased from 0.3113 to 0.3668, moving closer to the target value of 1. This represents an improvement of 0.0555.

2. **Loss Reduction**: The loss decreased from 0.4743 to 0.4009, a reduction of 0.0734 (approximately 15.5% reduction).

3. **Weight Updates**:
   - **W1**: Increased from 0.5 to 0.5162 (gradient = -0.1618, so weight increases: 0.5 - 0.1×(-0.1618) = 0.5162)
   - **W2**: Remained at -0.5 (gradient = 0, so no change)
   - **W3**: Increased from 0.5 to 0.5857 (gradient = -0.8573, so weight increases: 0.5 - 0.1×(-0.8573) = 0.5857)

4. **Network Behavior**: The weight updates have successfully moved the network's output closer to the desired output of 1, demonstrating that gradient descent is working correctly. The network is learning to reduce the error between its prediction and the true label.

---

## Verification Notes

- All calculations use at least 4 decimal places for accuracy
- Sigmoid function: \( \sigma(z) = \frac{1}{1 + e^{-z}} \)
- Sigmoid derivative: \( \sigma'(z) = \sigma(z)(1 - \sigma(z)) \)
- MSE Loss: \( L = (y_{pred} - y_{true})^2 \)
- MSE Loss derivative: \( \frac{\partial L}{\partial y_{pred}} = 2(y_{pred} - y_{true}) \)

