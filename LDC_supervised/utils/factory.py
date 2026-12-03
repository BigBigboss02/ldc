from models.lwf import LwF

def get_model(model_name, args):
    name = model_name.lower()
    if name == "lwf":
        if args.get("ldc_source_anchored", False):
            from models.lwf_source_anchored import SourceAnchoredLwF

            return SourceAnchoredLwF(args)
        return LwF(args)
    else:
        assert 0
