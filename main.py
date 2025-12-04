from task import Task
from utils.distributed import cleanup_distributed
from utils.config import get_argument_parser

if __name__ == "__main__":
    args = get_argument_parser().parse_args()

    try:
        # Check if OREO mode
        if args.mode in ['oreo_sft', 'oreo_rl']:
            from learning.oreo_task import OREOTask
            task = OREOTask(args)

            if args.mode == 'oreo_sft':
                task.train_sft()
            elif args.mode == 'oreo_rl':
                task.train_oreo()

        elif args.mode == 'test' and hasattr(args, 'reasoning_dataset'):
            # OREO testing mode (check if reasoning_dataset is set)
            try:
                from learning.oreo_task import OREOTask
                task = OREOTask(args)
                task.test()
            except:
                # Fall back to standard task if OREO not available
                task = Task(args)
                task.test()

        else:
            # Standard mode (existing functionality)
            task = Task(args)
            if args.mode == 'train':
                task.train(val=args.val)
            elif args.mode == 'test':
                task.test()

    finally:
        # Cleanup distributed training
        cleanup_distributed()