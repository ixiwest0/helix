import math
import pickle

import numpy
import torch


def _as_float_array(data):
    return numpy.asarray(data, dtype=numpy.float32)


def _cox_loss(theta, ytime, ystatus):
    order = torch.argsort(ytime, descending=True)
    theta = theta[order]
    ystatus = ystatus[order]
    log_risk = torch.logcumsumexp(theta, dim=0)
    return -torch.mean((theta - log_risk) * ystatus)


def _l2_penalty(model):
    penalty = torch.zeros((), dtype=torch.float32, device=next(model.parameters()).device)
    for name, param in model.named_parameters():
        if "weight" in name:
            penalty = penalty + torch.sum(param.pow(2))
    return penalty


class CoxMlp(torch.nn.Module):
    def __init__(self, x_train, rng=None, n_samples=None, node_map=None, input_split=None):
        super().__init__()
        if input_split is not None:
            raise NotImplementedError("The PyTorch backend currently supports input_split=None")
        if node_map is not None:
            raise NotImplementedError("The PyTorch backend currently supports node_map=None")

        x_train = _as_float_array(x_train)
        n_features = x_train.shape[1]
        hidden_nodes = int(math.ceil(n_features ** 0.5))

        self.node_map = [[(n_features, [0], hidden_nodes)]]
        self.input_split = input_split
        self.n_samples = x_train.shape[0] if n_samples is None else n_samples
        self.rng = rng
        self.x_train = x_train
        self.network = torch.nn.Sequential(
            torch.nn.Linear(n_features, hidden_nodes),
            torch.nn.Tanh(),
            torch.nn.Linear(hidden_nodes, 1, bias=False),
        )

    def forward(self, x):
        return self.network(x).reshape(-1)

    def predictNewData(self, x_test):
        self.eval()
        with torch.no_grad():
            x_test = torch.as_tensor(_as_float_array(x_test))
            return self.forward(x_test).detach().cpu().numpy()


def predictNewData(model, x_test):
    return model.predictNewData(x_test)


def defineModelParams(model_params):
    L2_reg = model_params['L2_reg'] if "L2_reg" in model_params else numpy.exp(-1)
    node_map = model_params['node_map'] if "node_map" in model_params else None
    input_split = model_params['input_split'] if "input_split" in model_params else None
    return(L2_reg, node_map, input_split)


def defineSearchParams(search_params):
    method = search_params['method'] if "method" in search_params else "nesterov"
    learning_rate = float(search_params['learning_rate']) if "learning_rate" in search_params else 0.01
    momentum = float(search_params['momentum']) if "momentum" in search_params else 0.9
    lr_decay = search_params['lr_decay'] if "lr_decay" in search_params else 0.9
    lr_growth = search_params['lr_growth'] if "lr_growth" in search_params else 1.0
    eval_step = search_params['eval_step'] if "eval_step" in search_params else 23
    max_iter = search_params['max_iter'] if "max_iter" in search_params else 10000
    stop_threshold = search_params['stop_threshold'] if "stop_threshold" in search_params else 0.995
    patience = search_params['patience'] if "patience" in search_params else 2000
    patience_incr = search_params['patience_incr'] if "patience_incr" in search_params else 2
    rand_seed = search_params['rand_seed'] if "rand_seed" in search_params else 123
    return(method, learning_rate, momentum, lr_decay, lr_growth, eval_step, max_iter, stop_threshold, patience, patience_incr, rand_seed)


def defineCVParams(cv_params):
    cv_seed = cv_params['cv_seed'] if "cv_seed" in cv_params else 1
    n_folds = cv_params['n_folds'] if "n_folds" in cv_params else 10
    cv_metric = cv_params['cv_metric'] if "cv_metric" in cv_params else "loglikelihood"
    search_iters = cv_params['search_iters'] if "search_iters" in cv_params else 3
    L2_range = cv_params['L2_range'] if "L2_range" in cv_params else [-5,-1]
    return(cv_seed, n_folds, cv_metric, search_iters, L2_range)


def trainCoxMlp(x_train, ytime_train, ystatus_train, model_params=dict(), search_params=dict(), verbose=False):
    L2_reg, node_map, input_split = defineModelParams(model_params)
    method, learning_rate, momentum, lr_decay, lr_growth, eval_step, max_iter, stop_threshold, patience, patience_incr, rand_seed = defineSearchParams(search_params)
    validation_data = search_params.get("validation_data")

    torch.manual_seed(rand_seed)
    numpy.random.seed(rand_seed)

    x_train = _as_float_array(x_train)
    ytime_train = _as_float_array(ytime_train)
    ystatus_train = _as_float_array(ystatus_train)

    model = CoxMlp(x_train=x_train, rng=numpy.random.RandomState(rand_seed), n_samples=ytime_train.shape[0], node_map=node_map, input_split=input_split)
    x_tensor = torch.as_tensor(x_train)
    ytime_tensor = torch.as_tensor(ytime_train)
    ystatus_tensor = torch.as_tensor(ystatus_train)
    if validation_data is not None:
        x_val, ytime_val, ystatus_val = validation_data
        x_val_tensor = torch.as_tensor(_as_float_array(x_val))
        ytime_val_tensor = torch.as_tensor(_as_float_array(ytime_val))
        ystatus_val_tensor = torch.as_tensor(_as_float_array(ystatus_val))
    else:
        x_val_tensor = None
        ytime_val_tensor = None
        ystatus_val_tensor = None

    use_nesterov = method == "nesterov"
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=learning_rate,
        momentum=momentum if method in ("momentum", "nesterov") else 0.0,
        nesterov=use_nesterov,
    )

    if method == "momentum":
        print("Using momentum gradient")
    elif method == "nesterov":
        print("Using nesterov accelerated gradient")
    else:
        print("Using gradient descent")

    print("training model")
    best_cost = numpy.inf
    cost_iter = numpy.inf
    current_lr = learning_rate
    history = {
        "iteration": [],
        "train_loss": [],
        "val_loss": [],
        "val_cindex": [],
        "learning_rate": [],
    }

    for iter in range(max_iter):
        optimizer.zero_grad()
        theta = model(x_tensor)
        loss = _cox_loss(theta, ytime_tensor, ystatus_tensor) + float(L2_reg) * _l2_penalty(model)
        loss.backward()
        optimizer.step()

        if iter % eval_step == 0:
            cost_iter = float(loss.detach().cpu().item())
            model.eval()
            with torch.no_grad():
                history["iteration"].append(iter)
                history["train_loss"].append(cost_iter)
                history["learning_rate"].append(current_lr)
                if x_val_tensor is not None:
                    val_theta = model(x_val_tensor)
                    val_loss = _cox_loss(val_theta, ytime_val_tensor, ystatus_val_tensor) + float(L2_reg) * _l2_penalty(model)
                    history["val_loss"].append(float(val_loss.detach().cpu().item()))
                    history["val_cindex"].append(CIndex(model, _as_float_array(x_val), _as_float_array(ytime_val), _as_float_array(ystatus_val)))
                else:
                    history["val_loss"].append(numpy.nan)
                    history["val_cindex"].append(numpy.nan)
            model.train()
            if cost_iter > best_cost:
                current_lr *= lr_decay
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                if verbose == 2:
                    print(('Decreasing learning rate: %f') % current_lr)
            else:
                current_lr *= lr_growth
                for group in optimizer.param_groups:
                    group["lr"] = current_lr
                if verbose == 2:
                    print(('Increasing learning rate: %f') % current_lr)

            if cost_iter < best_cost * stop_threshold:
                best_cost = cost_iter
                if verbose:
                    print(('cost: %f, iteration: %i') % (best_cost, iter))
                patience = max(patience, iter * patience_incr)

            if iter >= patience:
                break

    model.training_history = history
    print(('total iterations: %f') % iter)
    return(model, cost_iter)


def CVLoglikelihood(model, x_full, ytime_full, ystatus_full, x_train, ytime_train, ystatus_train):
    theta_full = torch.as_tensor(model.predictNewData(x_full), dtype=torch.float32)
    ytime_full = torch.as_tensor(_as_float_array(ytime_full))
    ystatus_full = torch.as_tensor(_as_float_array(ystatus_full))
    theta_train = torch.as_tensor(model.predictNewData(x_train), dtype=torch.float32)
    ytime_train = torch.as_tensor(_as_float_array(ytime_train))
    ystatus_train = torch.as_tensor(_as_float_array(ystatus_train))
    return float(-_cox_loss(theta_full, ytime_full, ystatus_full) + _cox_loss(theta_train, ytime_train, ystatus_train))


def CIndex(model, x_test, ytime_test, ystatus_test):
    concord = 0.
    total = 0.
    ytime_test = numpy.asarray(ytime_test)
    ystatus_test = numpy.asarray(ystatus_test, dtype=bool)
    theta = model.predictNewData(x_test)
    for i in range(ystatus_test.shape[0]):
        if ystatus_test[i] == 1:
            for j in range(ystatus_test.shape[0]):
                if ytime_test[j] > ytime_test[i]:
                    total = total + 1
                    if theta[j] < theta[i]:
                        concord = concord + 1
                    elif theta[j] == theta[i]:
                        concord = concord + 0.5
    return(concord / total if total else numpy.nan)


def _kfold_indices(n_samples, n_folds, seed):
    rng = numpy.random.RandomState(seed)
    indices = numpy.arange(n_samples)
    rng.shuffle(indices)
    folds = numpy.array_split(indices, n_folds)
    for fold_id in range(n_folds):
        test_idx = folds[fold_id]
        train_idx = numpy.concatenate([folds[i] for i in range(n_folds) if i != fold_id])
        yield train_idx, test_idx


def crossValidate(x_train, ytime_train, ystatus_train, model_params=dict(), search_params=dict(), cv_params=dict(), verbose=False):
    cv_seed, n_folds, cv_metric, search_iters, L2_range = defineCVParams(cv_params)
    cv_likelihoods = numpy.zeros([n_folds], dtype=numpy.dtype("float64"))
    k = 0
    for traincv, testcv in _kfold_indices(ytime_train.shape[0], n_folds, cv_seed):
        x_train_cv = x_train[traincv]
        ytime_train_cv = ytime_train[traincv]
        ystatus_train_cv = ystatus_train[traincv]

        model, cost_iter = trainCoxMlp(x_train=x_train_cv, ytime_train=ytime_train_cv, ystatus_train=ystatus_train_cv, model_params=model_params, search_params=search_params, verbose=verbose)

        x_test_cv = x_train[testcv]
        ytime_test_cv = ytime_train[testcv]
        ystatus_test_cv = ystatus_train[testcv]

        if cv_metric == "loglikelihood":
            cv_likelihoods[k] = CVLoglikelihood(model, x_train, ytime_train, ystatus_train, x_train_cv, ytime_train_cv, ystatus_train_cv)
        else:
            cv_likelihoods[k] = CIndex(model, x_test_cv, ytime_test_cv, ystatus_test_cv)
        k += 1

    return(cv_likelihoods)


def L2CVSearch(x_train, ytime_train, ystatus_train, model_params=dict(), search_params=dict(), cv_params=dict(), verbose=False):
    cv_seed, n_folds, cv_metric, search_iters, L2_range = defineCVParams(cv_params)
    step_size = float(abs(L2_range[1] - L2_range[0]) / 2)
    L2_reg = float(L2_range[0] + L2_range[1]) / 2
    cv_likelihoods = numpy.zeros([0, n_folds], dtype=float)
    L2_reg_params = numpy.zeros([0], dtype="float")
    mean_cvpl = numpy.zeros([0], dtype="float")
    best_cvpl = -numpy.inf
    best_L2 = L2_reg

    for offset in [0.0]:
        model_params['L2_reg'] = numpy.exp(L2_reg + offset)
        cvpl = crossValidate(x_train, ytime_train, ystatus_train, model_params, search_params, cv_params, verbose=verbose)
        cv_likelihoods = numpy.concatenate((cv_likelihoods, [cvpl]), axis=0)
        L2_reg_params = numpy.append(L2_reg_params, L2_reg + offset)
        mean_cvpl = numpy.append(mean_cvpl, numpy.mean(cvpl))
        best_cvpl = numpy.mean(cvpl)

    for i in range(search_iters):
        step_size = step_size / 2
        for candidate in [best_L2 + step_size, best_L2 - step_size]:
            model_params['L2_reg'] = numpy.exp(candidate)
            cvpl = crossValidate(x_train, ytime_train, ystatus_train, model_params, search_params, cv_params, verbose=verbose)
            cv_likelihoods = numpy.concatenate((cv_likelihoods, [cvpl]), axis=0)
            L2_reg_params = numpy.append(L2_reg_params, candidate)
            mean_cvpl = numpy.append(mean_cvpl, numpy.mean(cvpl))
            if numpy.mean(cvpl) > best_cvpl:
                best_cvpl = numpy.mean(cvpl)
                best_L2 = candidate

    idx = numpy.argsort(L2_reg_params)
    return(cv_likelihoods[idx], L2_reg_params[idx], mean_cvpl[idx])


def L2CVProfile(x_train, ytime_train, ystatus_train, model_params=dict(), search_params=dict(), cv_params=dict(), verbose=False):
    cv_seed, n_folds, cv_metric, search_iters, L2_range = defineCVParams(cv_params)
    cv_likelihoods = numpy.zeros([len(L2_range), n_folds], dtype=float)
    mean_cvpl = numpy.zeros(len(L2_range), dtype="float")

    for i in range(len(L2_range)):
        model_params['L2_reg'] = numpy.exp(L2_range[i])
        cvpl = crossValidate(x_train, ytime_train, ystatus_train, model_params, search_params, cv_params, verbose=verbose)
        cv_likelihoods[i] = cvpl
        mean_cvpl[i] = numpy.mean(cvpl)

    return(cv_likelihoods, L2_range, mean_cvpl)


def L2Profile(x_train, ytime_train, ystatus_train, x_validation, ytime_validation, ystatus_validation, model_params=dict(), search_params=dict(), cv_params=dict(), verbose=False):
    cv_seed, n_folds, cv_metric, search_iters, L2_range = defineCVParams(cv_params)
    likelihoods = []
    for i in range(len(L2_range)):
        model_params['L2_reg'] = numpy.exp(L2_range[i])
        model, cost_iter = trainCoxMlp(x_train=x_train, ytime_train=ytime_train, ystatus_train=ystatus_train, model_params=model_params, search_params=search_params, verbose=verbose)

        x_full = numpy.concatenate([x_train, x_validation], axis=0)
        ytime_full = numpy.concatenate([ytime_train, ytime_validation])
        ystatus_full = numpy.concatenate([ystatus_train, ystatus_validation])

        if cv_metric == "loglikelihood":
            likelihoods.append(CVLoglikelihood(model, x_full, ytime_full, ystatus_full, x_train, ytime_train, ystatus_train))
        else:
            likelihoods.append(CIndex(model, x_validation, ytime_validation, ystatus_validation))

    return(likelihoods, L2_range)


def varImportance(model, x_train, ytime_train, ystatus_train):
    theta = model.predictNewData(x_train)
    baseline = torch.as_tensor(theta, dtype=torch.float32)
    ytime = torch.as_tensor(_as_float_array(ytime_train))
    ystatus = torch.as_tensor(_as_float_array(ystatus_train))
    PL_train = float(-_cox_loss(baseline, ytime, ystatus))

    PL_mod = numpy.zeros([x_train.shape[1]])
    for k in range(x_train.shape[1]):
        if (k+1) % 100 == 0:
            print(str(k+1) + "...")
        xk_train = numpy.copy(x_train)
        xk_train[:, k] = numpy.mean(x_train[:, k])
        theta_mod = torch.as_tensor(model.predictNewData(xk_train), dtype=torch.float32)
        PL_mod[k] = float(-_cox_loss(theta_mod, ytime, ystatus))

    return(PL_train - PL_mod)


def saveModel(model, file_name):
    with open(file_name, "wb") as f:
        pickle.dump(model, f)


def loadModel(file_name):
    with open(file_name, "rb") as f:
        return pickle.load(f)
