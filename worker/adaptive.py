"""Run the installed GraphDeco trainer with a conservative late plateau check."""
import argparse
from pathlib import Path
import sys


class Converged(Exception):
    pass


def plateau(means, step, target):
    if len(means)<4 or not .9*target <= step < target:
        return False
    recent=means[-4:]
    return min(recent)>0 and max(recent)-min(recent)<.003*max(recent)


def main():
    sys.path.insert(0,str(Path(sys.argv.pop(1)).resolve().parent))
    import train
    import torch
    parser=argparse.ArgumentParser()
    data=train.ModelParams(parser)
    opt=train.OptimizationParams(parser)
    pipeline=train.PipelineParams(parser)
    parser.add_argument("--save_iterations",nargs="+",type=int)
    parser.add_argument("--test_iterations",nargs="+",type=int)
    parser.add_argument("--disable_viewer",action="store_true")
    args=parser.parse_args()
    train.safe_state(False)
    original=train.training_report
    losses,means=[],[]
    def report(*values):
        original(*values)
        step,loss,scene=values[1],values[3],values[7]
        losses.append(loss.detach())
        if len(losses)==200:
            means.append(float(torch.stack(losses).mean()))
            losses.clear()
            if plateau(means,step,args.iterations):
                scene.save(step)
                (Path(args.model_path)/"converged.txt").write_text(str(step))
                raise Converged
    train.training_report=report
    try:
        train.training(data.extract(args),opt.extract(args),pipeline.extract(args),
                       args.test_iterations,args.save_iterations+[args.iterations],[],None,-1)
    except Converged:
        print("Conservative loss plateau reached. Saved final model.")


if __name__=="__main__":
    main()
