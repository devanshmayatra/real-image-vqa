import torch


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot see a CUDA GPU in this job.")

    values = torch.arange(4, device="cuda")
    assert values.sum().item() == 6

    print(f"PyTorch: {torch.__version__}")
    print(f"Visible GPUs: {torch.cuda.device_count()}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("CUDA smoke test passed")


if __name__ == "__main__":
    main()