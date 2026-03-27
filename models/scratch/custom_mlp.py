import math
import torch
import torch.nn as nn


class CustomLinear(nn.Module):
    """
    A custom implementation of a Linear layer.
    Inheriting from nn.Module gives us tools to track parameters.
    """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # nn.Parameter automatically registers the tensor as a parameter of the module
        # so it appears in self.parameters() and optimizer can update it.
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        # Default PyTorch init uses kaiming uniform for weights, uniform for bias
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        # bias range: [-1/√fan_in, +1/√fan_in]
        # fan_in = number of inputs to this layer (in_features)
        # smaller fan_in → wider range → bias has more initial influence to compensate
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        # x configuration can be (..., in_features)
        # Out = x @ W^T + b
        return x @ self.weight.t() + self.bias

    def extra_repr(self):
        # Used for print(model) to show layer configuration
        return f"in_features={self.in_features}, out_features={self.out_features}"


class CustomReLU(nn.Module):
    """
    A custom implementation of the ReLU Activation layer using max.
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.maximum(x, torch.tensor(0.0, device=x.device, dtype=x.dtype))


class CustomMLP(nn.Module):
    """
    A simple Multi-Layer Perceptron using only custom components.
    """

    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()

        # Defining the architecture sequentially with our components.
        self.fc1 = CustomLinear(in_features, hidden_features)
        self.relu1 = CustomReLU()
        self.fc2 = CustomLinear(hidden_features, hidden_features)
        self.relu2 = CustomReLU()
        self.out = CustomLinear(hidden_features, out_features)

        # register_buffer: Used for states that should be saved in state_dict (e.g., BN running mean)
        # but are NOT parameters and shouldn't be optimized by gradients.
        self.register_buffer("forward_calls", torch.tensor(0, dtype=torch.long))

    def forward(self, x):
        # Check model.train() vs model.eval() modes via self.training
        if self.training:
            # We increment the buffer only during training phase
            self.forward_calls += 1

        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.out(x)
        return x


def inspect_shapes(model: nn.Module, x: torch.Tensor, skip: tuple = ()) -> None:
    """
    Registers a forward hook on every named sub-module, runs one forward
    pass, prints input/output shapes, then immediately removes all hooks.

    Args:
        skip: tuple of module types to exclude (e.g. skip=(nn.ReLU, CustomReLU))
    """
    hooks = []

    def make_hook(name: str):
        def hook(module, input, output):
            if skip and isinstance(module, skip):
                return

            # Robust input: handle tuple of tensors or a bare tensor
            in_shapes = [tuple(i.shape) for i in input if isinstance(i, torch.Tensor)]

            # Robust output: some modules (LSTM, transformers) return tuples
            if isinstance(output, torch.Tensor):
                out_shape = tuple(output.shape)
            else:
                out_shape = type(output).__name__

            print(f"  {name:<20} | in: {str(in_shapes):<24} -> out: {out_shape}")

        return hook

    for name, module in model.named_modules():
        if name:  # skip the root module itself
            hooks.append(module.register_forward_hook(make_hook(name)))

    print(f"\n{'Layer':<22} | {'Input shapes':<26}    {'Output shape'}")
    print("-" * 64)
    with torch.no_grad():
        model(x)

    for h in hooks:
        h.remove()


def main():
    # Set seed for reproducibility
    torch.manual_seed(42)

    # ------------------------------------------------------------
    # 1. Model Architecture
    # ------------------------------------------------------------
    print("\n--- 1. Architecture and Sub-modules ---")
    model = CustomMLP(in_features=1, hidden_features=16, out_features=1)
    print(model)

    # ------------------------------------------------------------
    # 2. Parameters vs Buffers
    # ------------------------------------------------------------
    print("\n--- 2. parameters() vs buffers() ---")

    print("Parameters:")
    for name, param in model.named_parameters():
        print(f"  {name}: {param.shape}, requires_grad={param.requires_grad}")

    print("\nBuffers:")
    for name, buf in model.named_buffers():
        print(f"  {name}: {buf.shape}, value={buf.item()}")

    # ------------------------------------------------------------
    # 3. forward() and model.train() vs model.eval()
    # ------------------------------------------------------------
    print("\n--- 3. forward() and model.train() vs model.eval() ---")

    x = torch.randn(5, 1)
    # x shape: [batch_size=5, in_features=1]

    model.train()
    model(x)
    # weight stored as [out, in], transposed at runtime for matmul: x @ weight.t()
    # CustomMLP(in_features=1, hidden_features=16, out_features=1)
    # fc1  = CustomLinear(in_features=1,  out_features=16) -> weight stored [16, 1]  -> .t() [1,16]
    # fc2  = CustomLinear(in_features=16, out_features=16) -> weight stored [16, 16] -> .t() [16,16]
    # out  = CustomLinear(in_features=16, out_features=1)  -> weight stored [1,  16] -> .t() [16,1]
    #
    # x [5,1] -> fc1   [5,1]  @ [1,16]  + bias [16] -> [5,16]
    #         -> relu1                               -> [5,16]
    #         -> fc2   [5,16] @ [16,16] + bias [16] -> [5,16]
    #         -> relu2                               -> [5,16]
    #         -> out   [5,16] @ [16,1]  + bias [1]  -> [5,1]
    print(f"Forward calls (train mode): {model.forward_calls.item()}")

    model(x)
    print(f"Forward calls (train mode again): {model.forward_calls.item()}")

    model.eval()
    model(x)
    print(
        f"Forward calls (eval mode - does NOT increment!): {model.forward_calls.item()}"
    )

    # ------------------------------------------------------------
    # 4. state_dict() and load_state_dict()
    # ------------------------------------------------------------
    print("\n--- 4. state_dict() and load_state_dict() ---")

    state = model.state_dict()

    print("state_dict parameter mapping:")
    for k, v in state.items():
        print(f"  {k}: {v.shape}")

    new_model = CustomMLP(1, 16, 1)

    print(f"New model initial forward calls buffer: {new_model.forward_calls.item()}")

    new_model.load_state_dict(state)

    print(
        f"New model after load_state_dict, forward calls buffer: {new_model.forward_calls.item()}"
    )

    # ------------------------------------------------------------
    # 5. Create Training Dataset
    # ------------------------------------------------------------
    print("\n--- 5. Linear Regression Dataset ---")

    x_train = torch.randn(200, 1)
    # Ground truth: y = 3x + 2  (with small Gaussian noise to simulate real data)
    # The model has never seen this equation — it must learn the slope (3) and intercept (2) from data
    # That's why predictions at step 8 should converge to approx: x=-1→-1, x=0→2, x=1→5, x=2→8, x=3→11
    y_train = 3 * x_train + 2 + torch.randn(200, 1) * 0.1
    print(f"x_train shape: {x_train.shape}")
    print(f"y_train shape: {y_train.shape}")

    # ------------------------------------------------------------
    # 6. Shape Inspection via Forward Hooks
    # ------------------------------------------------------------
    print("\n--- 6. Shape Inspection via Forward Hooks ---")

    model.eval()  # avoid incrementing forward_calls
    # x_train shape: [batch_size=200, in_features=1]
    # x [200,1] -> fc1   [200,1]  @ [1,16]  + bias [16] -> [200,16]
    #           -> relu1                                  -> [200,16]
    #           -> fc2   [200,16] @ [16,16] + bias [16]  -> [200,16]
    #           -> relu2                                  -> [200,16]
    #           -> out   [200,16] @ [16,1]  + bias [1]   -> [200,1]
    inspect_shapes(model, x_train)
    model.train()

    # ------------------------------------------------------------
    # 7. Training Loop
    # ------------------------------------------------------------
    print("\n--- 7. Training Model for 200 epochs ---")

    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for _ in range(200):
        optimizer.zero_grad()

        y_pred = model(x_train)

        loss = loss_fn(y_pred, y_train)

        loss.backward()

        optimizer.step()

    print(f"Final scalar training loss: {loss.item():.4f}")

    # ------------------------------------------------------------
    # 8. Model Evaluation
    # ------------------------------------------------------------
    print("\n--- 8. Evaluation ---")

    model.eval()

    test_x = torch.tensor([[-1.0], [0.0], [1.0], [2.0], [3.0]])
    with torch.no_grad():
        test_y = model(test_x)

    print("Predictions for x=[-1, 0, 1, 2, 3] (Expected approx: [-1, 2, 5, 8, 11]):")

    for val_x, val_y in zip(test_x.flatten().tolist(), test_y.flatten().tolist()):
        print(f"  x={val_x:>4.1f} -> y={val_y:>6.3f}")


if __name__ == "__main__":
    main()
