"""Optional CPU TabM learner; train-only preprocessing and bounded execution.

Upstream: yandex-research/tabm commit28e47ae301c92ec37787dde1ce923a0793f405b4.
Adapted from the frozen manual-tools study. The neural core is vendored under
Apache-2.0 in frankenml_tabm_vendor.py. Torch is imported only when requested;
this module never installs dependencies, downloads weights or substitutes a
different learner. The surrounding worker supplies hard memory/time limits.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import time
import warnings


class TabMDependencyError(ImportError):
    """The explicitly selected optional neural learner cannot be imported."""


def require_torch():
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise TabMDependencyError("TabM requires a working optional torch CPU runtime; no fallback was run") from exc
    return torch


TABM_PARAMS = frozenset({"k", "d_block", "n_blocks", "dropout", "learning_rate", "weight_decay",
    "batch_size", "prediction_batch_size", "max_epochs", "patience", "min_delta", "gradient_clip",
    "max_categories", "max_onehot_features", "numeric_transform", "best_iteration"})


def normalize_tabm_params(provided):
    """Bound explicit architecture/resource knobs without importing torch."""
    import numpy as np
    if not isinstance(provided, dict):
        raise ValueError("candidate.params must be a dictionary")
    bounds = {"k": (1, 64), "d_block": (8, 1024), "n_blocks": (1, 8),
        "batch_size": (1, 4096), "prediction_batch_size": (1, 4096), "max_epochs": (1, 6000),
        "best_iteration": (1, 6000), "patience": (1, 1000), "max_categories": (2, 1024),
        "max_onehot_features": (2, 16384)}
    floats = {"dropout": (0., .8), "learning_rate": (1e-5, .1), "weight_decay": (0., 1.),
        "min_delta": (0., 1.), "gradient_clip": (1e-5, 100.)}
    result = {}
    for key, value in provided.items():
        if key not in TABM_PARAMS:
            continue
        if key == "numeric_transform":
            if value not in {"quantile", "standard"}:
                raise ValueError("TabM numeric_transform must be quantile or standard")
            result[key] = value
            continue
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating))
                or not math.isfinite(value)):
            raise ValueError("TabM parameters must be finite numeric values")
        low, high = (bounds if key in bounds else floats)[key]
        if key in bounds and float(value) != int(value):
            raise ValueError("TabM integer parameter cannot be fractional: " + key)
        result[key] = int(min(high, max(low, value))) if key in bounds else float(min(high, max(low, value)))
    return result, [str(key) for key in provided if key not in TABM_PARAMS]


@dataclass(frozen=True)
class TabMConfig:
    k: int = 16
    d_block: int = 128
    n_blocks: int = 3
    dropout: float = .1
    learning_rate: float = .002
    weight_decay: float = .0003
    batch_size: int = 256
    prediction_batch_size: int = 512
    max_epochs: int = 1000
    patience: int = 12
    min_delta: float = 1e-8
    gradient_clip: float = 1.
    max_categories: int = 128
    max_onehot_features: int = 4096
    numeric_transform: str = 'quantile'
    prediction_reserve_seconds: float = 30.
    prediction_reserve_fraction: float = .05

    def __post_init__(self):
        for key in ('k','d_block','n_blocks','batch_size','prediction_batch_size','max_epochs','patience','max_categories','max_onehot_features'):
            if type(getattr(self,key)) is not int or getattr(self,key)<1:raise ValueError('Positive integer required: '+key)
        if self.max_categories<2:raise ValueError('Category capacity includes unknown and missing')
        if self.numeric_transform not in ('quantile','standard'):raise ValueError('Unknown numeric transform')
        for key in ('learning_rate','gradient_clip'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<=0:raise ValueError('Invalid '+key)
        for key in ('weight_decay','min_delta','prediction_reserve_seconds','prediction_reserve_fraction'):
            if not math.isfinite(getattr(self,key)) or getattr(self,key)<0:raise ValueError('Invalid '+key)
        if not 0<=self.dropout<1 or self.prediction_reserve_fraction>=.5:raise ValueError('Invalid dropout or reserve')


def _check_time(deadline):
    if time.monotonic()>=deadline:raise TimeoutError('TabM absolute deadline exhausted')


def _category_key(value):
    import numpy as np
    import pandas as pd
    if pd.isna(value):return None
    if isinstance(value,np.generic):value=value.item()
    return type(value).__name__+':'+str(value)


class MixedPreprocessor:
    """Training-only quantiles/scales and bounded categorical vocabularies.

    Category0 is unseen/rare,1 is missing. Text is merely categorical here;
    semantic text processing belongs to a separate model and is not claimed.
    """
    def __init__(self,config=None,seed=20261028):
        self.config=config or TabMConfig();self.seed=seed

    def fit(self,X,deadline=math.inf):
        import numpy as np
        import pandas as pd
        from sklearn.preprocessing import QuantileTransformer
        _check_time(deadline)
        if not isinstance(X,pd.DataFrame):X=pd.DataFrame(X)
        if not len(X) or not len(X.columns) or not X.columns.is_unique:raise ValueError('Nonempty matrix with unique columns required')
        self.columns_=list(X.columns)
        self.numeric_=[c for c in X if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        self.categorical_=[c for c in X if c not in self.numeric_]
        self.medians_=[];self.centers_=[];self.scales_=[];self.quantiles_=None
        if self.numeric_:
            values=X[self.numeric_].to_numpy(dtype=float,na_value=np.nan,copy=True);values[~np.isfinite(values)]=np.nan
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',RuntimeWarning);medians=np.nanmedian(values,axis=0)
            self.medians_=np.nan_to_num(medians,nan=0.)
            filled=np.where(np.isfinite(values),values,self.medians_)
            self.centers_=filled.mean(axis=0);self.scales_=filled.std(axis=0)
            self.scales_=np.where(self.scales_>1e-12,self.scales_,1.)
            if self.config.numeric_transform=='quantile' and len(X)>1:
                self.quantiles_=QuantileTransformer(n_quantiles=min(1000,len(X)),output_distribution='normal',
                    subsample=max(10000,min(200000,len(X))),random_state=self.seed).fit(filled)
        self.vocabularies_={};self.cardinalities_=[];self.truncated_columns_=[]
        capacity=min(self.config.max_categories,self.config.max_onehot_features//max(1,len(self.categorical_)))
        if self.categorical_ and capacity<2:raise ValueError('Categorical schema exceeds configured one-hot budget')
        for column in self.categorical_:
            _check_time(deadline)
            counts={}
            for value in X[column]:
                key=_category_key(value)
                if key is not None:counts[key]=counts.get(key,0)+1
            keys=sorted(counts,key=lambda k:(-counts[k],k))[:capacity-2]
            self.vocabularies_[column]={key:i+2 for i,key in enumerate(keys)}
            self.cardinalities_.append(len(keys)+2)
            if len(counts)>len(keys):self.truncated_columns_.append(str(column))
        _check_time(deadline)
        return self

    def transform(self,X,deadline=math.inf):
        import numpy as np
        import pandas as pd
        _check_time(deadline)
        if not isinstance(X,pd.DataFrame):X=pd.DataFrame(X,columns=self.columns_)
        if list(X.columns)!=self.columns_:raise ValueError('Feature schema/order differs from training')
        numeric=None;categorical=None
        if self.numeric_:
            values=X[self.numeric_].to_numpy(dtype=float,na_value=np.nan)
            missing=~np.isfinite(values);filled=np.where(missing,self.medians_,values)
            transformed=self.quantiles_.transform(filled) if self.quantiles_ is not None else (filled-self.centers_)/self.scales_
            numeric=np.ascontiguousarray(np.concatenate([transformed,missing],axis=1),dtype=np.float32)
            if not np.isfinite(numeric).all():raise ValueError('Nonfinite preprocessed numeric input')
        if self.categorical_:
            categorical=np.empty((len(X),len(self.categorical_)),dtype=np.int64)
            for i,column in enumerate(self.categorical_):
                _check_time(deadline);vocabulary=self.vocabularies_[column]
                categorical[:,i]=[1 if (key:=_category_key(value)) is None else vocabulary.get(key,0) for value in X[column]]
        _check_time(deadline)
        return numeric,categorical

    def summary(self):
        return {'numeric_columns':[str(c) for c in self.numeric_],'categorical_columns':[str(c) for c in self.categorical_],
            'numeric_transform':self.config.numeric_transform,'numeric_missing_indicators':len(self.numeric_),
            'category_cardinalities':self.cardinalities_,'truncated_category_columns':self.truncated_columns_,
            'fit_rows_source':'training_only','category_unknown_code':0,'category_missing_code':1,
            'semantic_text_model':False}


def _load_tabm():
    require_torch()
    try:
        from frankenml_tabm_vendor import TabM
    except (ImportError, OSError) as exc:
        raise TabMDependencyError("Vendored TabM could not load its optional CPU runtime") from exc
    return TabM


def per_head_loss(logits,target,task_type,sample_weight=None,*,regression_loss="squared"):
    import torch
    import torch.nn.functional as F
    if task_type=='regression':
        error=logits[:,:,0]-target[:,None]
        loss=error.abs() if regression_loss=="absolute" else error.square()
    else:
        labels=target[:,None].expand(-1,logits.shape[1])
        loss=F.cross_entropy(logits.flatten(0,1),labels.reshape(-1),reduction='none').reshape_as(labels)
    per_row=loss.mean(dim=1)
    if sample_weight is None:return per_row.mean()
    return (per_row*sample_weight).sum()/sample_weight.sum().clamp_min(torch.finfo(per_row.dtype).eps)


def mean_prediction(logits,task_type):
    return logits[:,:,0].mean(dim=1) if task_type=='regression' else logits.softmax(dim=-1).mean(dim=1)


def metric_value(y,prediction,metric):
    from frankenml_metrics import score_predictions
    return float(score_predictions(y,prediction,metric))


class TabMAdapter:
    supports_prediction_deadline = True
    def __init__(self,task_type,metric=None,*,seconds=600,threads=8,seed=20261028,config=None,
                 target_transform="none"):
        if task_type not in ('regression','classification'):raise ValueError('Only ordinary regression/classification supported')
        if not math.isfinite(seconds) or seconds<=0:raise ValueError('Positive finite seconds required')
        if type(threads) is not int or not 1<=threads<=8:raise ValueError('Threads must be1..8')
        self.task_type=task_type;self.metric=metric or ('rmse' if task_type=='regression' else 'macro_f1')
        from frankenml_metrics import CLASSIFICATION_METRICS, REGRESSION_METRICS
        allowed={'regression':REGRESSION_METRICS,'classification':CLASSIFICATION_METRICS}
        if self.metric not in allowed[task_type]:raise ValueError('Unsupported task metric')
        if type(seed) is not int or not 0<=seed<2**32:raise ValueError('Seed must be nonnegative32-bit integer')
        self.seconds=float(seconds);self.threads=threads;self.seed=seed
        if target_transform not in {"none","log1p","signed_log1p"}:
            raise ValueError("Unsupported target transform")
        self.target_transform=target_transform
        self.config=config if isinstance(config,TabMConfig) else TabMConfig(**(config or {}))
        self.model_=None;self.metadata_={}

    def _predict_tensors(self,tensors,deadline):
        import numpy as np
        import torch
        count=len(next(t for t in tensors if t is not None));parts=[]
        self.model_.eval()
        with torch.no_grad():
            for begin in range(0,count,self.config.prediction_batch_size):
                _check_time(deadline)
                batch=tuple(t[begin:begin+self.config.prediction_batch_size] if t is not None else None for t in tensors)
                parts.append(mean_prediction(self.model_(*batch),self.task_type).cpu().numpy())
                _check_time(deadline)
        if not parts:return np.empty((0,len(self.classes_))) if self.task_type=='classification' else np.empty(0)
        result=np.concatenate(parts)
        return result*self.target_scale_+self.target_mean_ if self.task_type=='regression' else result

    def fit(self,X_train,y_train,X_valid=None,y_valid=None,*,deadline=None,sample_weight=None,classes=None,
            fixed_epochs=None,score_callback=None):
        self.fitted_=False;self.model_=None
        if deadline is not None and not math.isfinite(float(deadline)):raise ValueError('Finite absolute fit deadline required')
        if fixed_epochs is not None:
            if type(fixed_epochs) is not int or fixed_epochs<1 or fixed_epochs>self.config.max_epochs:raise ValueError('Fixed epochs must be1..max_epochs')
            if X_valid is not None or y_valid is not None:raise ValueError('Fixed-epoch refit must not receive validation data')
        elif X_valid is None or y_valid is None:raise ValueError('Early stopping requires explicit validation; use fit_fixed for refit')
        started=time.monotonic();deadline=min(started+self.seconds,math.inf if deadline is None else float(deadline))
        _check_time(deadline)
        import numpy as np
        torch=require_torch()
        TabM=_load_tabm();_check_time(deadline)
        previous_threads=torch.get_num_threads();torch.set_num_threads(self.threads)
        best_state=None;history=[];self.best_epoch_=0;updates=0;epochs_completed=0;stop_reason='max_epochs'
        self.fitted_=False
        reserve=min(self.config.prediction_reserve_seconds,max(0.,deadline-started)*self.config.prediction_reserve_fraction)
        training_deadline=deadline-reserve
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(self.seed)
                self.preprocessor_=MixedPreprocessor(self.config,self.seed).fit(X_train,training_deadline)
                train_arrays=self.preprocessor_.transform(X_train,training_deadline)
                valid_arrays=self.preprocessor_.transform(X_valid,training_deadline) if fixed_epochs is None else (None,None)
                train_tensors=tuple(torch.from_numpy(a) if a is not None else None for a in train_arrays)
                valid_tensors=tuple(torch.from_numpy(a) if a is not None else None for a in valid_arrays)
                y=np.asarray(y_train);yv=np.asarray(y_valid) if fixed_epochs is None else np.empty(0)
                if y.ndim!=1 or len(y)!=len(X_train) or (fixed_epochs is None and (yv.ndim!=1 or len(yv)!=len(X_valid) or not len(yv))):raise ValueError('Invalid aligned targets')
                self.target_mean_=0.;self.target_scale_=1.;self.classes_=None
                if self.task_type=='regression':
                    y=y.astype(float);yv=yv.astype(float)
                    if not np.isfinite(y).all() or not np.isfinite(yv).all():raise ValueError('Nonfinite target')
                    self.target_mean_=float(y.mean());self.target_scale_=max(float(y.std()),1e-12)
                    target=torch.as_tensor((y-self.target_mean_)/self.target_scale_,dtype=torch.float32);d_out=1
                else:
                    self.classes_=np.asarray(classes if classes is not None else np.unique(y))
                    if len(self.classes_)<2 or len(set(self.classes_.tolist()))!=len(self.classes_):raise ValueError('Need at least two distinct classes')
                    mapping={value:i for i,value in enumerate(self.classes_.tolist())}
                    if not set(y.tolist())<=set(mapping):raise ValueError('Training class absent from declared class axis')
                    try:
                        target=torch.as_tensor([mapping[v] for v in y],dtype=torch.long);yv=np.asarray([mapping[v] for v in yv])
                    except KeyError as exc:raise ValueError('Validation label absent from training') from exc
                    d_out=len(self.classes_)
                weights=None
                if sample_weight is not None:
                    w=np.asarray(sample_weight,dtype=float)
                    if w.shape!=y.shape or not np.isfinite(w).all() or (w<0).any() or not w.sum()>0:raise ValueError('Invalid training sample weights')
                    weights=torch.as_tensor(w/w.mean(),dtype=torch.float32)
                self.model_=TabM.make(n_num_features=0 if train_arrays[0] is None else train_arrays[0].shape[1],
                    cat_cardinalities=self.preprocessor_.cardinalities_,d_out=d_out,k=self.config.k,d_block=self.config.d_block,
                    n_blocks=self.config.n_blocks,dropout=self.config.dropout,num_embeddings=None)
                try:
                    optimizer=torch.optim.AdamW(self.model_.parameters(),lr=self.config.learning_rate,weight_decay=self.config.weight_decay)
                except (ImportError, OSError) as exc:
                    raise TabMDependencyError("TabM optimizer requires the complete optional torch CPU runtime") from exc
                from frankenml_metrics import direction
                rng=np.random.default_rng(self.seed);maximize=direction(self.metric)=='maximize'
                best=-math.inf if maximize else math.inf;stale=0;last_epoch_seconds=0.
                for epoch in range(1,(fixed_epochs or self.config.max_epochs)+1):
                    if time.monotonic()+last_epoch_seconds>=training_deadline:
                        stop_reason='deadline';break
                    epoch_start=time.monotonic();self.model_.train();order=rng.permutation(len(y));epoch_loss=0.;seen=0
                    try:
                        for start in range(0,len(y),self.config.batch_size):
                            _check_time(training_deadline);index=torch.as_tensor(order[start:start+self.config.batch_size],dtype=torch.long)
                            batch=tuple(t[index] if t is not None else None for t in train_tensors)
                            optimizer.zero_grad(set_to_none=True)
                            loss=per_head_loss(self.model_(*batch),target[index],self.task_type,
                                weights[index] if weights is not None else None,
                                regression_loss="absolute" if self.metric=="mae" else "squared")
                            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite TabM loss')
                            loss.backward();torch.nn.utils.clip_grad_norm_(self.model_.parameters(),self.config.gradient_clip)
                            optimizer.step();updates+=1;epoch_loss+=float(loss.detach())*len(index);seen+=len(index)
                        if fixed_epochs is None:
                            prediction=self._predict_tensors(valid_tensors,training_deadline)
                            if score_callback is not None:
                                value=float(score_callback(yv,prediction))
                            elif self.task_type=='regression':
                                from frankenml_models import _inverse_target
                                value=metric_value(_inverse_target(yv,self.target_transform),
                                    _inverse_target(prediction,self.target_transform),self.metric)
                            else:value=metric_value(yv,prediction,self.metric)
                            if not math.isfinite(value):raise ValueError('Nonfinite validation metric')
                        else:value=None
                        _check_time(training_deadline)
                    except TimeoutError:
                        stop_reason='deadline';break
                    epochs_completed=epoch;last_epoch_seconds=time.monotonic()-epoch_start
                    improved=True if fixed_epochs is not None else ((value>best+self.config.min_delta) if maximize else (value<best-self.config.min_delta))
                    if improved:
                        best=value;self.best_epoch_=epoch;best_state={k:v.detach().clone() for k,v in self.model_.state_dict().items()};stale=0
                    else:stale+=1
                    history.append({'epoch':epoch,'validation_metric':value,'training_mean_head_loss':epoch_loss/max(1,seen),
                        'elapsed_seconds':time.monotonic()-started,'selected':improved})
                    if stale>=self.config.patience:stop_reason='patience';break
                if fixed_epochs is not None:
                    if epochs_completed!=fixed_epochs:raise TimeoutError('Fixed-epoch TabM refit incomplete; no partial refit publication')
                    stop_reason='fixed_epochs_completed'
                if best_state is None:raise TimeoutError('No complete trained TabM validation checkpoint within budget')
                self.model_.load_state_dict(best_state);self.model_.eval();self.fitted_=True
                self.metadata_={'model':'TabM','upstream_commit':'28e47ae301c92ec37787dde1ce923a0793f405b4',
                    'neural_model_trained':True,
                    'implementation':'basic_tabm_no_numerical_embeddings_cpu_adapted','config':asdict(self.config),
                    'threads':self.threads,'device':'cpu','seed':self.seed,'task_type':self.task_type,'metric':self.metric,
                    'classes':None if self.classes_ is None else self.classes_.tolist(),'train_rows':len(y),'valid_rows':len(yv),
                    'best_epoch':self.best_epoch_,'epochs_completed':epochs_completed,'optimizer_updates':updates,
                    'best_validation_metric':best,'early_stopping_direction':'maximize' if maximize else 'minimize',
                    'stop_reason':stop_reason,'fit_seconds':time.monotonic()-started,'prediction_reserve_seconds':reserve,
                    'target_standardization':{'mean':self.target_mean_,'scale':self.target_scale_},
                    'preprocessing':self.preprocessor_.summary(),'history':history,'full_refit':fixed_epochs is not None,
                    'fixed_epochs_requested':fixed_epochs,'validation_labels_used':fixed_epochs is None,
                    'sample_weighted':weights is not None,'no_runtime_downloads':True,'torch_version':torch.__version__,
                    'objective':('per_head_absolute_error' if self.metric=='mae' else 'per_head_squared_error')
                        if self.task_type=='regression' else 'per_head_cross_entropy',
                    'selection_target_transform':self.target_transform,
                    'deadline_policy':'cooperative checks between CPU batches; caller process watchdog needed for a strict OS wall ceiling'}
        finally:torch.set_num_threads(previous_threads)
        return self

    def fit_fixed(self,X_train,y_train,*,epochs,deadline=None,sample_weight=None,classes=None):
        """Train exactly predeclared epochs without receiving any validation labels."""
        return self.fit(X_train,y_train,deadline=deadline,sample_weight=sample_weight,classes=classes,fixed_epochs=epochs)

    def predict(self,X,*,deadline=None):
        if not getattr(self,'fitted_',False):raise RuntimeError('No validated trained checkpoint available')
        import torch
        if deadline is not None and not math.isfinite(float(deadline)):raise ValueError('Finite absolute prediction deadline required')
        deadline=math.inf if deadline is None else float(deadline);_check_time(deadline)
        previous_threads=torch.get_num_threads();torch.set_num_threads(self.threads)
        try:
            # Transform and predict by bounded batches, including categorical/one-hot expansion.
            import numpy as np
            parts=[]
            for begin in range(0,len(X),self.config.prediction_batch_size):
                batch=X.iloc[begin:begin+self.config.prediction_batch_size] if hasattr(X,'iloc') else X[begin:begin+self.config.prediction_batch_size]
                arrays=self.preprocessor_.transform(batch,deadline)
                tensors=tuple(torch.from_numpy(a) if a is not None else None for a in arrays)
                parts.append(self._predict_tensors(tensors,deadline))
            result=np.concatenate(parts) if parts else (np.empty((0,len(self.classes_))) if self.task_type=='classification' else np.empty(0))
            if not np.isfinite(result).all():raise ValueError('Nonfinite prediction')
            _check_time(deadline);return result
        finally:torch.set_num_threads(previous_threads)

    def predict_proba(self,X,*,deadline=None):
        if self.task_type!='classification':raise ValueError('predict_proba requires classification')
        return self.predict(X,deadline=deadline)

