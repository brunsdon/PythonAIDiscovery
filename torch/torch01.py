import asyncio
import torch
import numpy as np

async def main():
    # torch.cuda.is_available()
    # print("Torch is available and CUDA is enabled." if torch.cuda.is_available() else "Torch is available but CUDA is not enabled.")
    # x = torch.rand(5, 4)
    # print(x)

    data = [[1, 2, 3], [4, 5, 6]]
    x_data = torch.tensor(data)
    print(f"Tensor from data: {x_data}")

    np_array = np.array(data)
    print(f"NumPy array: {np_array}")
    x_np = torch.from_numpy(np_array)
    print(f"Tensor from NumPy array: {x_np}")
    print(x_np.device)


if __name__ == "__main__":
    asyncio.run(main())