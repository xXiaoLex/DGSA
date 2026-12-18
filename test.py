import torch
import dgl

try:
    from dgl import graphbolt as gb
    print(f"DGL Version: {dgl.__version__}")
    print("GraphBolt found and imported successfully!")
except ImportError as e:
    print(f"GraphBolt import failed: {e}")
except AttributeError:
    print("DGL installed, but GraphBolt module not found in this distribution.")


print(f"CUDA Available: {torch.cuda.is_available()}")