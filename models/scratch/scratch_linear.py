import torch


class ScratchLinear:
    def __init__(self, in_features, out_features):
        """
        Manually implement linear layer without nn.Linear.
        """
        # Proper initialization (Xavier-ish)
        # weights shape: [in_features, out_features]
        # e.g. ScratchLinear(2, 1) → weights: [2, 1]
        self.weights = torch.randn(in_features, out_features) / (in_features**0.5)
        self.weights.requires_grad_(True)

        # bias shape: [out_features]
        # e.g. ScratchLinear(2, 1) → bias: [1]
        # initialized to zero → adds nothing until optimizer updates it
        self.bias = torch.zeros(out_features, requires_grad=True)

    def __call__(self, x):
        # x shape:           [batch_size, in_features]   e.g. [2, 2]
        # self.weights shape: [in_features, out_features] e.g. [2, 1]
        # x @ self.weights → [batch_size, out_features]  e.g. [2, 1]
        # + self.bias      → broadcasts [out_features]   e.g. [1]
        # output shape:      [batch_size, out_features]  e.g. [2, 1]
        return x @ self.weights + self.bias

    def parameters(self):
        return [self.weights, self.bias]


def inspect_gradients():
    print("=== Gradient Intuition with ScratchLinear ===\n")

    torch.manual_seed(42)
    model = ScratchLinear(2, 1)
    # weights shape: [in_features=2, out_features=1]
    # bias shape:    [out_features=1] → zeros until optimizer updates it
    print(f"Initial weights:\n{model.weights}")

    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    # x shape: [batch_size=2, in_features=2]

    y_true = torch.tensor([[5.0], [11.0]])
    # y_true shape: [batch_size=2, out_features=1]
    print(f"TARGETS: {y_true.view(-1).tolist()}\n")

    # ===============================
    # 1. Initial forward pass
    # ===============================
    y_pred = model(x)
    # x @ weights → [2, 2] @ [2, 1] = [2, 1]
    # + bias      → [2, 1] + [1]    = [2, 1]  (bias broadcasts across batch)
    # y_pred shape: [batch_size=2, out_features=1]

    loss = ((y_pred - y_true) ** 2).mean()
    # (y_pred - y_true) shape: [2, 1]  element-wise diff
    # ** 2                    : [2, 1]  element-wise square
    # .mean()                 : scalar  average over all elements

    print("--- Step 1: Initial Forward Pass (Very Bad!)---")
    print(f"Predictions: {y_pred.view(-1).tolist()}")
    print(f"Loss: {loss.item():.4f}")
    print(
        f"Gradients before backward? weights.grad: {model.weights.grad}, bias.grad: {model.bias.grad}\n"
    )

    # ===============================
    # 2. First backward
    # ===============================
    loss.backward()
    print("--- Step 2: After 1st backward() ---")
    print(f"Gradients (weights):\n{model.weights.grad}")
    print(f"Gradients (bias):\n{model.bias.grad}\n")

    # ===============================
    # 3. Second backward (accumulation!)
    # ===============================
    y_pred2 = model(x)
    loss2 = ((y_pred2 - y_true) ** 2).mean()
    loss2.backward()  # NO zero_grad() -> accumulation

    print("--- Step 3: After 2nd backward() (gradients ACCUMULATE!) ---")
    print(f"Predictions (no update yet): {y_pred2.view(-1).tolist()}")
    print(f"Loss: {loss2.item():.4f}")
    print(f"Accumulated gradients (weights):\n{model.weights.grad}")
    print(f"Accumulated gradients (bias):\n{model.bias.grad}\n")

    # ===============================
    # 4. Manual optimizer step
    # ===============================
    lr = 0.01
    with torch.no_grad():
        for p in model.parameters():
            p -= lr * p.grad

    print("--- Step 4: After manual optimizer step ---")
    print(f"Updated weights:\n{model.weights}")
    print(f"Updated bias:\n{model.bias}\n")

    # ===============================
    # 5. Zero gradients
    # ===============================
    for p in model.parameters():
        p.grad.zero_()

    print("--- Step 5: After zero_grad() ---")
    print(f"weights.grad: {model.weights.grad}")
    print(f"bias.grad: {model.bias.grad}\n")

    # ===============================
    # 6. Third backward (clean slate)
    # ===============================
    y_pred3 = model(x)
    loss3 = ((y_pred3 - y_true) ** 2).mean()
    loss3.backward()

    print("Loss before step:", loss.item())
    print("Loss after step:", loss3.item())

    print("--- Step 6: After 3rd backward() (clean gradients) ---")
    print(f"Predictions after weight update: {y_pred3.view(-1).tolist()}")
    print(f"Loss: {loss3.item():.4f}")
    print(f"New gradients (weights):\n{model.weights.grad}")
    print(f"New gradients (bias):\n{model.bias.grad}\n")

    # ===============================
    # 7. Backward twice on same graph (expected error)
    # ===============================
    print("--- Step 7: Trying backward twice on same graph ---")
    try:
        loss3.backward()
    except RuntimeError as e:
        print("[Expected RuntimeError]")
        print(
            "You can't call backward() twice on the same graph without retain_graph=True"
        )
        print(e)

    # ===============================
    # 8. Best practice: full training loop (fresh model, independent)
    # ===============================

    # Fresh model so this step is fully independent from steps 1-7
    print("\n--- Step 8: 1000-step training loop (Best Practice) ---")
    torch.manual_seed(42)
    clean_model = ScratchLinear(2, 1)
    # x:      [batch_size=2, in_features=2]
    # y_true: [batch_size=2, out_features=1]
    print(f"Loss before training: {((clean_model(x) - y_true) ** 2).mean().item():.4f}")

    for _ in range(1000):
        y_pred_with_steps = clean_model(x)
        # y_pred_with_steps shape: [2, 1]  ([2,2] @ [2,1] + [1])
        loss_with_steps = ((y_pred_with_steps - y_true) ** 2).mean()
        # loss shape: scalar

        loss_with_steps.backward()

        with torch.no_grad():
            for p in clean_model.parameters():
                p -= 0.01 * p.grad  # in-place weight update

        for p in clean_model.parameters():
            p.grad.zero_()  # clear gradients before next step

    print(f"Loss after 1000 steps: {loss_with_steps.item():.4f}")
    print(f"Final weights:\n{clean_model.weights}")
    print(f"Final bias:\n{clean_model.bias}")

    """
    Deep networks often have MANY valid solutions that fit the training data perfectly.
    Optimization just finds one of them.
    This is closely related to modern ML ideas like:
    - implicit regularization
    - flat minima
    - overparameterization
    """


if __name__ == "__main__":
    inspect_gradients()
