try:
    from .cox_nnet import *
except ModuleNotFoundError as exc:
    if exc.name != "theano":
        raise
    from .cox_nnet_torch import *
