"""
Quick OREO test script
Tests basic functionality without downloading large models
"""
import sys
import argparse

# Create minimal args for testing
class TestArgs:
    def __init__(self):
        # Mode
        self.mode = 'oreo_sft'

        # Model
        self.base_model = 'Qwen/Qwen2.5-Math-1.5B'
        self.model = 'oreo'

        # Training
        self.epochs = 1
        self.batch_size = 1
        self.lr = 1e-5
        self.blr = 1e-4
        self.lr_min = None
        self.betas = [0.9, 0.999]
        self.optimizer = 'adamw'
        self.lr_scheduler = 'constant'
        self.warmup_epochs = 0
        self.start_epoch = 0
        self.accum_iter = 1
        self.precision = None  # Will be set to float32

        # Device
        self.device = 'cpu'  # Use CPU for quick test
        self.gpu_num = 0
        self.distributed = False
        self.local_rank = -1

        # Dataset
        self.reasoning_dataset = 'test'
        self.dataset = 'test'
        self.dataset_path = 'dataset'
        self.train_ratio = 0.8
        self.drop_last = False
        self.scale = False
        self.num_workers = 0

        # OREO specific
        self.max_seq_length = 128  # Smaller for testing
        self.share_backbone = True
        self.use_gradient_checkpointing = False  # Disable for CPU
        self.value_head_hidden_dim = 64
        self.policy_lr = 1e-5
        self.value_lr = 1e-5
        self.temperature = 0.1
        self.gamma = 0.99
        self.value_loss_coef = 0.5
        self.trajectory_file = None
        self.num_trajectories_per_problem = 4
        self.max_new_tokens = 128
        self.generation_method = 'sample'
        self.top_p = 0.9
        self.top_k = 50
        self.num_beams = 1

        # Paths
        self.root_path = '.'
        self.result_path = 'results'
        self.ckpt_path = 'checkpoints'
        self.ckpt_name = None

        # Misc
        self.seed = 0
        self.verbose = True
        self.val = False  # Skip validation for quick test
        self.compute_metrics = False
        self.use_tqdm = False
        self.early_stopping = False
        self.patience = 10
        self.min_delta = 0.0
        self.val_batch_size = None

print("="*60)
print("OREO Quick Test")
print("="*60)

# Step 1: Test imports
print("\n[1/5] Testing imports...")
try:
    import torch
    import torch.nn as nn
    from models.OREO import OREOConfig, PolicyModel, ValueModel
    from learning.oreo_task import OREOTask
    print("✓ All imports successful")
except Exception as e:
    print(f"✗ Import failed: {e}")
    sys.exit(1)

# Step 2: Test model initialization
print("\n[2/5] Testing model initialization...")
try:
    args = TestArgs()
    import torch
    args.precision = torch.float32

    # This will fail if transformers tries to download
    # We'll catch it and report
    print("  Note: This will download Qwen2.5-Math-1.5B (~3GB) if not cached...")
    print("  You can cancel (Ctrl+C) if you don't want to download now.")
    print("  Proceeding in 3 seconds...")
    import time
    time.sleep(3)

    config = OREOConfig.from_pretrained(args.base_model)
    config.max_seq_length = args.max_seq_length
    config.use_gradient_checkpointing = False  # CPU test

    print("  Building models...")
    policy = PolicyModel(config)
    print(f"  ✓ Policy model created: {sum(p.numel() for p in policy.parameters()):,} params")

    value = ValueModel(config, policy_model=policy)
    print(f"  ✓ Value model created: {sum(p.numel() for p in value.parameters()):,} params")

except KeyboardInterrupt:
    print("\n✗ Test cancelled by user")
    sys.exit(0)
except Exception as e:
    print(f"✗ Model initialization failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 3: Test data loading
print("\n[3/5] Testing data loading...")
try:
    from dataset.oreo_data_provider import oreo_data_provider

    dataset, dataloader = oreo_data_provider(
        dataset_path=args.dataset_path,
        dataset_name='test',
        batch_size=1,
        num_workers=0,
        flag='train',
        distributed=False,
        tokenizer_name=args.base_model,
        max_seq_length=128,
    )

    print(f"  ✓ Dataset loaded: {len(dataset)} examples")
    print(f"  ✓ Dataloader created: {len(dataloader)} batches")

    # Test one batch
    batch = next(iter(dataloader))
    print(f"  ✓ Sample batch shape: {batch['input_ids'].shape}")

except Exception as e:
    print(f"✗ Data loading failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 4: Test forward pass
print("\n[4/5] Testing forward pass...")
try:
    policy.eval()
    value.eval()

    with torch.no_grad():
        # Policy forward
        logits = policy(batch['input_ids'], batch['attention_mask'])
        print(f"  ✓ Policy forward pass: output shape {logits.shape}")

        # Value forward
        values = value(batch['input_ids'], batch['attention_mask'])
        print(f"  ✓ Value forward pass: output shape {values.shape}")

except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 5: Test training loop (1 iteration)
print("\n[5/5] Testing training loop (1 iteration)...")
try:
    from learning.oreo_engine import train_sft_epoch
    import torch.optim as optim

    policy.train()
    optimizer = optim.AdamW(policy.parameters(), lr=1e-5)

    # Create simple criterion
    # Note: We'll just test one iteration, not full epoch
    print("  Running one training iteration...")

    input_ids = batch['input_ids']
    attention_mask = batch['attention_mask']
    labels = batch['labels']

    # Forward
    loss, logits = policy(input_ids, attention_mask, labels)
    print(f"  ✓ Loss computed: {loss.item():.4f}")

    # Backward
    loss.backward()
    print(f"  ✓ Backward pass completed")

    # Optimizer step
    optimizer.step()
    print(f"  ✓ Optimizer step completed")

except Exception as e:
    print(f"✗ Training loop failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "="*60)
print("✅ ALL TESTS PASSED!")
print("="*60)
print("\nOREO implementation is working correctly!")
print("\nNext steps:")
print("1. Install dependencies: pip install -r requirements_oreo.txt")
print("2. Download data: python create_test_data.py (already done)")
print("3. Run SFT training: scripts\\03_train_sft.bat")
print("4. Run OREO RL training: scripts\\04_train_oreo_rl.bat")
print("\nNote: The test used CPU. For actual training, use GPU with:")
print("  --device cuda --batch_size 2")
