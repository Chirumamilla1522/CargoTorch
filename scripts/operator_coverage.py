"""Inventory native ATen overloads declared by the pinned PyTorch wheel."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
import torchgen
from torchgen.gen import parse_native_yaml

TARGET_VERSION = "2.9.0"
DISPATCHER_OPERATORS = {
    "add.Scalar": "AddScalar",
    "add.Scalar_out": "AddScalarOut",
    "add.Tensor": "Add",
    "add.out": "AddOut",
    "add_.Scalar": "AddScalarInPlace",
    "add_.Tensor": "AddInPlace",
    "clone": "Clone",
    "conj": "Conj",
    "contiguous": "Contiguous",
    "copy_": "Copy",
    "detach": "Detach",
    "expand": "Expand",
    "matmul": "Matmul",
    "matmul.out": "MatmulOut",
    "permute": "Permute",
    "reshape": "Reshape",
    "resolve_conj": "ResolveConj",
    "select.int": "Select",
    "slice.Tensor": "Slice",
    "sum": "Sum",
    "sum.IntList_out": "SumDimsOut",
    "sum.dim_IntList": "SumDims",
    "sum.out": "SumOut",
    "to.dtype": "ToDType",
    "transpose.int": "Transpose",
    "transpose_": "TransposeInPlace",
    "unsqueeze": "Unsqueeze",
    "view": "View",
    "zero_": "Zero",
}
CHECKPOINT3_BATCH1_OPERATORS = {
    "empty_strided": "EmptyStrided",
    "full": "Full",
    "full_like": "FullLike",
    "sub.Tensor": "Sub",
    "sub.Scalar": "SubScalar",
    "to.device": "ToDevice",
    "prod": "Prod",
    "prod.dim_int": "ProdDim",
    **{name: f"Factory({fill})" for name, fill in
       {"empty.memory_format": 0, "zeros": 0, "ones": 1}.items()},
    **{name: f"Like({fill})" for name, fill in
       {"empty_like": 0, "zeros_like": 0, "ones_like": 1}.items()},
    **{name: f"Unary(TypedTensor::{name})" for name in
       ("exp", "log", "sqrt", "square", "sigmoid", "tanh", "isnan", "isinf",
        "isfinite", "signbit", "logical_not", "all", "any", "min", "max")},
    **{name: f"Binary(TypedTensor::{method})" for name, method in
       {"mul.Tensor": "mul", "div.Tensor": "div", "minimum": "minimum", "maximum": "maximum",
        "logical_and": "logical_and", "logical_or": "logical_or", "logical_xor": "logical_xor"}.items()},
    **{name: f"Scalar(TypedTensor::{method})" for name, method in
       {"mul.Scalar": "mul_scalar", "div.Scalar": "div_scalar"}.items()},
    **{f"{op}.Tensor": f"Binary(TypedTensor::{op})" for op in ("eq", "ne", "lt", "le", "gt", "ge")},
    **{f"{op}.Scalar": f"Scalar(TypedTensor::{op}_scalar)" for op in ("eq", "ne", "lt", "le", "gt", "ge")},
    **{name: f"Reduce(TypedTensor::{method})" for name, method in
       {"mean.dim": "mean_dims", "nansum": "nansum", "nanmean": "nanmean"}.items()},
    **{name: f"AxisReduce(TypedTensor::{name})" for name in ("amin", "amax", "logsumexp")},
    **{f"{name}.dims": f"TruthReduce(TypedTensor::{name}_dims)" for name in ("all", "any")},
    "mean": "Mean",
}
CHECKPOINT3_BATCH2_OPERATORS = {
    "index.Tensor": "Index",
    "index_put": "IndexPut",
    "index_put_": "IndexPutInPlace",
    "put": "Put",
    "put_": "PutInPlace",
    "take_along_dim": "TakeAlong",
    "index_add": "IndexAdd",
    "scatter_reduce.two": "ScatterReduce",
    "scatter_reduce_.two": "ScatterReduceInPlace",
    "index_reduce": "IndexReduce",
    "where.ScalarOther": "WhereScalarOther",
    "where.ScalarSelf": "WhereScalarSelf",
    "where.Scalar": "WhereScalar",
    "masked_fill_.Scalar": "MaskedFillInPlace",
    "masked_scatter_": "MaskedScatterInPlace",
    "nonzero_static": "NonzeroStatic",
    "sort": "Sort",
    "sort.stable": "SortStable",
    "argsort": "Argsort",
    "argsort.stable": "ArgsortStable",
    "topk": "Topk",
    "kthvalue": "Kthvalue",
    "as_strided": "AsStrided",
    "narrow": "Narrow",
    "flatten.using_ints": "Flatten",
    "diagonal": "Diagonal",
    "unfold": "Unfold",
    "movedim.intlist": "Movedim",
    "cat": "Join(TypedTensor::cat)",
    "stack": "Join(TypedTensor::stack)",
    "squeeze": "Squeeze",
    "squeeze.dim": "Dim(TypedTensor::squeeze_dim)",
    "squeeze.dims": "SqueezeDims",
    "split.Tensor": "Partition(TypedTensor::split)",
    "chunk": "Partition(TypedTensor::chunk)",
    "tensor_split.sections": "Partition(TypedTensor::tensor_split)",
    "split_with_sizes": "SplitSizes",
    "tensor_split.indices": "TensorSplitIndices",
    "unbind.int": "ManyDim(TypedTensor::unbind)",
    "where": "Many(TypedTensor::where_indices)",
    **{name: f"Unary(TypedTensor::{name})" for name in
       ("nonzero", "argwhere", "msort", "median", "nanmedian")},
    **{name: f"Binary(TypedTensor::{name})" for name in ("take", "masked_select")},
    **{name: f"DimIndex(TypedTensor::{name})" for name in ("gather", "index_select")},
    **{name: f"Triple(TypedTensor::{method})" for name, method in
       {"where.self": "where_tensor", "masked_scatter": "masked_scatter",
        "masked_fill.Tensor": "masked_fill_tensor"}.items()},
    "masked_fill.Scalar": "MaskScalar(TypedTensor::masked_fill)",
    **{name: f"IndexWrite(TypedTensor::{method})" for name, method in
       {"scatter.src": "scatter", "scatter_add": "scatter_add", "index_copy": "index_copy"}.items()},
    **{name: f"IndexValue(TypedTensor::{method})" for name, method in
       {"scatter.value": "scatter_value", "index_fill.int_Scalar": "index_fill"}.items()},
    **{f"{name}.dim": f"DimFlagPair(TypedTensor::{name}_dim)" for name in ("median", "nanmedian")},
    **{name: f"DimPair(TypedTensor::{name})" for name in ("cummax", "cummin")},
    **{name: f"Scan(TypedTensor::{name})" for name in ("cumsum", "cumprod")},
    "logcumsumexp": "Dim(TypedTensor::logcumsumexp)",
}
# A mapped row is partial until it covers the full reference schema contract.
# Mappings describe strided CPU kernels and the available Meta shape rules.
VIEWS = {
    "reshape": ("TypedTensor::reshape_inferred", "Shares storage for compatible strides"),
    "permute": ("TypedTensor::permute", "Storage-sharing view"),
    "transpose.int": ("TypedTensor::transpose", "Storage-sharing view"),
    "view": ("TypedTensor::view", "Shape overload with concrete sizes"),
    "as_strided": ("TypedTensor::as_strided", "Shared storage with nonnegative strides"),
    "expand": ("TypedTensor::expand", "Zero-stride view with concrete sizes"),
    "slice.Tensor": ("TypedTensor::slice", "Positive step"),
    "select.int": ("TypedTensor::select", "Integer axis and index"),
    "narrow": ("TypedTensor::narrow", "Integer start and length"),
    "diagonal": ("TypedTensor::diagonal", "Integer axes and offset"),
    "flatten.using_ints": ("TypedTensor::flatten", "Inclusive integer axis range"),
    "squeeze": ("TypedTensor::squeeze", "Removes all size-one dimensions"),
    "squeeze.dim": ("TypedTensor::squeeze_dim", "Single integer axis"),
    "unsqueeze": ("TypedTensor::unsqueeze", "Single integer axis"),
    "unfold": ("TypedTensor::unfold", "Storage-sharing sliding windows"),
    "contiguous": ("TypedTensor::contiguous", "Default row-major format"),
    "stride.int": ("TypedTensor::stride", "Concrete sizes and strides"),
    "sym_stride.int": ("TypedTensor::stride", "Concrete strides"),
    "sym_numel": ("TypedTensor::numel", "Concrete sizes"),
    "sym_is_contiguous": ("TypedTensor::is_contiguous", "Default row-major format"),
    "sym_storage_offset": ("TypedTensor::storage_offset", "Concrete offset"),
    "cat": ("TypedTensor::cat", "Dtype promotion and supported CPU and Meta stride layouts"),
    "stack": ("TypedTensor::stack", "Dtype promotion and equal-shaped inputs"),
    "split.Tensor": ("TypedTensor::split", "Fixed-size storage-sharing pieces"),
    "split_with_sizes": ("TypedTensor::split_with_sizes", "Explicit lengths"),
    "chunk": ("TypedTensor::chunk", "Storage-sharing chunks"),
    "unbind.int": ("TypedTensor::unbind", "Removes the integer axis in each view"),
    "squeeze.dims": ("TypedTensor::squeeze_dims", "Multiple integer axes"),
    "movedim.int": ("TypedTensor::movedim", "Single source and destination axis"),
    "movedim.intlist": ("TypedTensor::movedim", "Simultaneous axis movement"),
    "moveaxis.int": ("TypedTensor::movedim", "Single source and destination axis"),
    "moveaxis.intlist": ("TypedTensor::movedim", "Simultaneous axis movement"),
    "swapdims": ("TypedTensor::transpose", "Storage-sharing axis swap"),
    "swapaxes": ("TypedTensor::transpose", "Storage-sharing axis swap"),
    "t": ("TypedTensor::t", "Rank at most two"),
    "mT": ("TypedTensor::matrix_transpose", "Transpose of the last two dimensions"),
    "mH": ("TypedTensor::adjoint", "Conjugate transpose"),
    "adjoint": ("TypedTensor::adjoint", "Conjugate transpose"),
    "alias": ("TypedTensor::alias", "View sharing strides and storage"),
    "concat": ("TypedTensor::cat", "Alias for cat"),
    "concatenate": ("TypedTensor::cat", "Alias for cat"),
    "split.sizes": ("TypedTensor::split_with_sizes", "Explicit lengths"),
    "tensor_split.sections": ("TypedTensor::tensor_split", "Balanced sections, including empty outputs"),
    "tensor_split.indices": ("TypedTensor::tensor_split_at", "Slice endpoints"),
    "tensor_split.tensor_indices_or_sections": ("TypedTensor::tensor_split_by", "Scalar or vector CPU I64 indices"),
    "hsplit.int": ("TypedTensor::hsplit", "Equal sections"),
    "hsplit.array": ("TypedTensor::hsplit_at", "Slice endpoints"),
    "vsplit.int": ("TypedTensor::vsplit", "Equal sections"),
    "vsplit.array": ("TypedTensor::vsplit_at", "Slice endpoints"),
    "dsplit.int": ("TypedTensor::dsplit", "Equal sections"),
    "dsplit.array": ("TypedTensor::dsplit_at", "Slice endpoints"),
    "atleast_1d": ("TypedTensor::atleast_1d", "Prepends a dimension to scalars"),
    "atleast_2d": ("TypedTensor::atleast_2d", "Creates a matrix view for scalars and vectors"),
    "atleast_3d": ("TypedTensor::atleast_3d", "Adds size-one axes for lower ranks"),
    "hstack": ("TypedTensor::hstack", "Concatenates vectors or columns"),
    "vstack": ("TypedTensor::vstack", "Concatenates rows"),
    "row_stack": ("TypedTensor::vstack", "Alias for vstack"),
    "dstack": ("TypedTensor::dstack", "Concatenates along the third axis"),
    "column_stack": ("TypedTensor::column_stack", "Promotes scalars and vectors to columns"),
}
REDUCTIONS = {
    "sum": ("TypedTensor::sum_dims", "Whole-tensor sum with optional dtype"),
    "sum.dim_IntList": ("TypedTensor::sum_dims", "Multiple axes, keepdim, and optional dtype"),
    "sum_to_size": ("TypedTensor::sum_to_size", "Concrete shapes compatible with broadcasting"),
    "mean": ("TypedTensor::mean_dims", "Whole-tensor mean with optional dtype"),
    "mean.dim": ("TypedTensor::mean_dims", "Multiple axes, keepdim, and optional dtype"),
    "prod": ("TypedTensor::prod", "Whole-tensor product with optional dtype and zero-safe pullback"),
    "prod.dim_int": ("TypedTensor::prod_dim", "Single axis and optional dtype"),
    "nansum": ("TypedTensor::nansum", "Ignores NaNs; optional dtype for supported combinations"),
    "nanmean": ("TypedTensor::nanmean", "Mean of non-NaN elements on one or more axes"),
    "amin": ("TypedTensor::amin", "Minimum and evenly split gradients across ties"),
    "amax": ("TypedTensor::amax", "Maximum and evenly split gradients across ties"),
    "min": ("TypedTensor::min", "Whole-tensor minimum"),
    "max": ("TypedTensor::max", "Whole-tensor maximum"),
    "min.dim": ("TypedTensor::min_dim", "Values and first I64 indices on one axis"),
    "max.dim": ("TypedTensor::max_dim", "Values and first I64 indices on one axis"),
    "argmin": ("TypedTensor::argmin", "First I64 indices"),
    "argmax": ("TypedTensor::argmax", "First I64 indices"),
    "aminmax": ("TypedTensor::aminmax", "Paired minima and maxima; derivative unavailable as in PyTorch"),
    "all": ("TypedTensor::all", "All elements nonzero; U8 input yields U8"),
    "all.dim": ("TypedTensor::all_dims", "Single integer axis"),
    "all.dims": ("TypedTensor::all_dims", "Integer axes or elementwise for an empty list"),
    "any": ("TypedTensor::any", "Any element nonzero; U8 input yields U8"),
    "any.dim": ("TypedTensor::any_dims", "Single integer axis"),
    "any.dims": ("TypedTensor::any_dims", "Integer axes or elementwise for an empty list"),
    "count_nonzero": ("TypedTensor::count_nonzero", "Optional integer axis"),
    "count_nonzero.dim_IntList": ("TypedTensor::count_nonzero_dims", "Multiple integer axes"),
    "logsumexp": ("TypedTensor::logsumexp", "Stable maximum shift on one or more axes"),
    "var": ("TypedTensor::var", "Whole-tensor variance with explicit correction"),
    "var.dim": ("TypedTensor::var", "Integer axes; supply correction 0 or 1"),
    "var.correction": ("TypedTensor::var", "Multiple dimensions and fractional correction"),
    "std": ("TypedTensor::std", "Whole-tensor standard deviation with explicit correction"),
    "std.dim": ("TypedTensor::std", "Integer axes; supply correction 0 or 1"),
    "std.correction": ("TypedTensor::std", "Multiple dimensions and fractional correction"),
    "var_mean": ("TypedTensor::var_mean", "Paired variance and mean with explicit correction"),
    "var_mean.dim": ("TypedTensor::var_mean", "Integer axes; supply correction 0 or 1"),
    "var_mean.correction": ("TypedTensor::var_mean", "Paired reduction with fractional correction"),
    "std_mean": ("TypedTensor::std_mean", "Paired standard deviation and mean with explicit correction"),
    "std_mean.dim": ("TypedTensor::std_mean", "Integer axes; supply correction 0 or 1"),
    "std_mean.correction": ("TypedTensor::std_mean", "Paired reduction with fractional correction"),
}

ORDERING = {
    "cumsum": ("TypedTensor::cumsum", "Inclusive axis scan with optional dtype"),
    "cumprod": ("TypedTensor::cumprod", "Inclusive product with zero-aware first-order backward"),
    "logcumsumexp": ("TypedTensor::logcumsumexp", "Stable signed-gradient backward for real inputs and complex support"),
    "cummax": ("TypedTensor::cummax", "Prefix values and last matching I64 index"),
    "cummin": ("TypedTensor::cummin", "Prefix values and last matching I64 index"),
    "sort": ("TypedTensor::sort", "Ascending or descending along a concrete axis"),
    "sort.stable": ("TypedTensor::sort", "Optional stable ordering of equal values"),
    "argsort": ("TypedTensor::argsort", "I64 sort permutation"),
    "argsort.stable": ("TypedTensor::argsort", "Stable or unstable I64 sort permutation"),
    "msort": ("TypedTensor::msort", "Sorts values along the first axis"),
    "topk": ("TypedTensor::topk", "Largest or smallest k with optional sorting; tied indices may vary"),
    "kthvalue": ("TypedTensor::kthvalue", "CPU median-of-three selection with I64 indices"),
    "median": ("TypedTensor::median", "Lower median over all elements"),
    "median.dim": ("TypedTensor::median_dim", "Lower median and selected indices"),
    "nanmedian": ("TypedTensor::nanmedian", "Lower median of non-NaN elements"),
    "nanmedian.dim": ("TypedTensor::nanmedian_dim", "Lower median of non-NaN elements and selected indices"),
}

INDEXED = {
    "gather": ("TypedTensor::gather", "I32 or I64 indices and dense gradients"),
    "take": ("TypedTensor::take", "Flattened I64 indices with negative indexing"),
    "take_along_dim": ("TypedTensor::take_along_dim", "Broadcasted non-indexed dimensions"),
    "index_select": ("TypedTensor::index_select", "Entire slices with scalar or vector indices"),
    "index_add": ("TypedTensor::index_add", "Scaled slice addition and repeated indices"),
    "index_copy": ("TypedTensor::index_copy", "I64 indexed slice replacement"),
    "index_fill.int_Scalar": ("TypedTensor::index_fill", "Fills entire slices; negative indices wrap"),
    "scatter.src": ("TypedTensor::scatter", "Indexed replacement with a tensor source"),
    "scatter.value": ("TypedTensor::scatter_value", "Indexed replacement with a scalar"),
    "scatter_add": ("TypedTensor::scatter_add", "Indexed addition; tracked source requires matching index shape"),
}
ADVANCED_INDEX = {
    "index.Tensor": ("TypedTensor::index", "Broadcast I32/I64 indices and masks; CPU values required for boolean index shapes; C32 forward only on CPU"),
    "_unsafe_index.Tensor": ("TypedTensor::unsafe_index", "CPU fallback checks integer index bounds"),
    "index_put": ("TypedTensor::index_put", "Broadcast replacement or accumulation; CPU C32 scalar mask fill also supported"),
    "_unsafe_index_put": ("TypedTensor::unsafe_index_put", "Checked CPU fallback for indexed assignment"),
    "index_put_": ("TypedTensor::index_put_", "In-place indexed assignment with autograd recording off"),
    "put": ("TypedTensor::put", "Flat logical I64 offsets, replacement or accumulation"),
    "put_": ("TypedTensor::put_", "In-place flat logical writes with autograd recording off"),
}
INDEXED_REDUCTIONS = {
    "scatter_reduce.two": ("TypedTensor::scatter_reduce", "Sum, product, mean, extrema, include_self, and real first-order gradients"),
    "scatter_reduce_.two": ("TypedTensor::scatter_reduce_", "In-place indexed element reduction with autograd recording off"),
    "index_reduce": ("TypedTensor::index_reduce", "Slice product, mean, and extrema; CPU backward without include_self requires I64 indices"),
    "index_reduce_": ("TypedTensor::index_reduce_", "In-place indexed slice reduction with autograd recording off"),
    "scatter.reduce": ("TypedTensor::scatter_reduce_legacy", "Deprecated tensor add and multiply overload; backward unavailable"),
    "scatter_.reduce": ("TypedTensor::scatter_reduce_legacy_", "Deprecated in-place tensor add and multiply overload"),
    "scatter.value_reduce": ("TypedTensor::scatter_value_reduce_legacy", "Deprecated scalar add and multiply overload; backward unavailable"),
    "scatter_.value_reduce": ("TypedTensor::scatter_value_reduce_legacy_", "Deprecated in-place scalar add and multiply overload"),
}
QUANTILES = {
    "quantile": ("TypedTensor::quantile", "Scalar or vector probabilities and five interpolation modes"),
    "quantile.scalar": ("TypedTensor::quantile_scalar", "Scalar probability and five interpolation modes"),
    "nanquantile": ("TypedTensor::nanquantile", "Ignores NaNs and supports probability gradients for linear interpolation"),
    "nanquantile.scalar": ("TypedTensor::nanquantile_scalar", "Ignores NaNs with a scalar probability"),
}

MASKS = {
    "where.self": ("TypedTensor::where_tensor", "Broadcasting, dtype promotion, and first-order branch gradients"),
    "where.ScalarSelf": ("TypedTensor::where_scalar_self", "Wrapped scalar for the true branch"),
    "where.ScalarOther": ("TypedTensor::where_scalar_other", "Wrapped scalar for the false branch"),
    "where.Scalar": ("TypedTensor::where_scalar", "Two wrapped scalars"),
    "where": ("TypedTensor::where_indices", "CPU per-axis nonzero coordinate vectors"),
    "masked_fill.Scalar": ("TypedTensor::masked_fill", "Broadcasted replacement with a scalar"),
    "masked_fill.Tensor": ("TypedTensor::masked_fill_tensor", "Rank-zero value with gradient"),
    "masked_fill_.Scalar": ("TypedTensor::masked_fill_", "In-place scalar fill with autograd recording off"),
    "masked_fill_.Tensor": ("TypedTensor::masked_fill_tensor_", "In-place rank-zero tensor fill with autograd recording off"),
    "masked_scatter": ("TypedTensor::masked_scatter", "Copies the source prefix into true positions"),
    "masked_scatter_": ("TypedTensor::masked_scatter_", "In-place masked scatter with autograd recording off"),
    "masked_scatter_backward": ("TypedTensor::masked_scatter_backward", "Selected values with zero padding to the source shape"),
    "masked_select": ("TypedTensor::masked_select", "Data-dependent CPU selection with broadcast masks"),
    "masked_select_backward": ("TypedTensor::masked_select_backward", "Scatters a flat gradient into the broadcasted input shape"),
    "nonzero": ("TypedTensor::nonzero", "Data-dependent CPU I64 coordinate matrix"),
    "nonzero_static": ("TypedTensor::nonzero_static", "I64 coordinates with a fixed size and padding value"),
    "nonzero_numpy": ("TypedTensor::nonzero_numpy", "CPU index vector for each axis, sharing storage"),
    "argwhere": ("TypedTensor::argwhere", "Alias for CPU nonzero"),
}

COMPARISONS = {
    f"{op}{suffix}.{overload}": (
        f"TypedTensor::{op}{'_scalar' if overload == 'Scalar' else ''}{suffix}",
        "In-place comparison with autograd recording off" if suffix else "Broadcasting and wrapped-scalar promotion",
    )
    for op in ("eq", "ne", "lt", "le", "gt", "ge")
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
LOGICAL = {
    f"logical_{op}{suffix}": (
        f"TypedTensor::logical_{op}{suffix}",
        "In-place truth-value write with autograd recording off" if suffix else "Elementwise truth-value test",
    )
    for op in ("and", "or", "xor", "not")
    for suffix in ("", "_")
}
BITWISE = {
    f"bitwise_{op}{suffix}.{overload}": (
        f"TypedTensor::bitwise_{op}{'_scalar' if overload != 'Tensor' else ''}{suffix}",
        "In-place bitwise write" if suffix else "Broadcasting integral and boolean values",
    )
    for op in ("and", "or", "xor")
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
BITWISE.update({
    f"bitwise_{op}.Scalar_Tensor": (f"TypedTensor::bitwise_{op}_scalar", "Commutative scalar-first overload")
    for op in ("and", "or", "xor")
})
BITWISE.update({
    "bitwise_not": ("TypedTensor::bitwise_not", "Integral bit complement or boolean inversion"),
    "bitwise_not_": ("TypedTensor::bitwise_not_", "In-place integral bit complement or boolean inversion"),
})
SHIFTS = {
    f"bitwise_{direction}_shift{suffix}.{overload}": (
        f"TypedTensor::bitwise_{direction}_shift{tail}{suffix}",
        "Broadcasting and defined CPU results for oversized shift counts",
    )
    for direction in ("left", "right")
    for suffix in ("", "_")
    for overload, tail in (("Tensor", ""), ("Tensor_Scalar", "_scalar"))
}
SHIFTS.update({
    f"bitwise_{direction}_shift.Scalar_Tensor": (
        f"TypedTensor::bitwise_{direction}_shift_from", "Shifts a wrapped scalar by tensor values",
    )
    for direction in ("left", "right")
})
BITWISE_ALIASES = {
    f"__{prefix}{op}__.{overload}": (
        f"TypedTensor::bitwise_{op}{'_scalar' if overload == 'Scalar' else ''}{suffix}", "Bitwise operator alias",
    )
    for op in ("and", "or", "xor")
    for prefix, suffix in (("", ""), ("i", "_"))
    for overload in ("Tensor", "Scalar")
}
SHIFT_ALIASES = {
    f"__{prefix}{direction[0]}shift__.{overload}": (
        f"TypedTensor::bitwise_{direction}_shift{'_scalar' if overload == 'Scalar' else ''}{suffix}", "Bit shift operator alias",
    )
    for direction in ("left", "right")
    for prefix, suffix in (("", ""), ("i", "_"))
    for overload in ("Tensor", "Scalar")
}
CLASSIFICATION = {
    op: (f"TypedTensor::{op}", "Elementwise boolean output")
    for op in ("isfinite", "isinf", "isnan", "isreal", "isposinf", "isneginf", "signbit")
}
PREDICATES = {
    **CLASSIFICATION,
    "equal": ("TypedTensor::equal", "Same-shape CPU equality after dtype promotion"),
    "isclose": ("TypedTensor::isclose", "Elementwise closeness with matching dtypes and optional NaN equality"),
    "allclose": ("TypedTensor::allclose", "True if all CPU elements are close"),
    "is_same_size": ("TypedTensor::is_same_size", "Compares concrete shapes"),
    "is_nonzero": ("TypedTensor::is_nonzero", "Reads the truth value of a single CPU element"),
    "item": ("TypedTensor::item", "Reads a single CPU element without losing integer precision"),
}

DIVISION = {
    f"{op}{suffix}.{overload}": (
        f"TypedTensor::div{'_scalar' if overload == 'Scalar' else ''}{suffix}",
        "In-place true division with autograd recording off" if suffix else "True division promotes integral inputs to F32",
    )
    for op in ("div", "divide", "true_divide")
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
ROUNDED_DIVISION = {
    f"{op}{suffix}.{overload}_mode": (
        f"TypedTensor::div{'_scalar' if overload == 'Scalar' else ''}_mode{suffix}",
        "True, floor, and truncating division; CPU reduced-precision truncation follows the scalar kernel",
    )
    for op in ("div", "divide")
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
FLOOR_DIVISION = {
    "floor_divide": ("TypedTensor::floor_divide", "Rounds toward negative infinity; backward unavailable"),
    "floor_divide.Scalar": ("TypedTensor::floor_divide_scalar", "Wrapped scalar divisor; backward unavailable"),
    "floor_divide_.Tensor": ("TypedTensor::floor_divide_", "In-place floor division with autograd recording off"),
    "floor_divide_.Scalar": ("TypedTensor::floor_divide_scalar_", "In-place floor division with a wrapped scalar"),
}
MODULO = {
    f"{op}{suffix}.{overload}": (
        f"TypedTensor::{op}{'_scalar' if overload == 'Scalar' else ''}{suffix}",
        "Remainder with the divisor sign" if op == "remainder" else "Remainder with the dividend sign",
    )
    for op in ("remainder", "fmod")
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
MODULO["remainder.Scalar_Tensor"] = ("TypedTensor::remainder_from", "Scalar dividend; backward unavailable")
COPY_SIGN = {
    f"copysign{suffix}.{overload}": (
        f"TypedTensor::copysign{'_scalar' if overload == 'Scalar' else ''}{suffix}",
        "Copies the sign bit; integral inputs promote to F32",
    )
    for suffix in ("", "_")
    for overload in ("Tensor", "Scalar")
}
EXTREMA = {
    "minimum": ("TypedTensor::minimum", "Propagates NaNs and divides gradients among ties"),
    "maximum": ("TypedTensor::maximum", "Propagates NaNs and divides gradients among ties"),
    "min.other": ("TypedTensor::minimum", "Alias for elementwise minimum"),
    "max.other": ("TypedTensor::maximum", "Alias for elementwise maximum"),
    "fmin": ("TypedTensor::fmin", "Ignores a single NaN and routes tied gradients to the left operand"),
    "fmax": ("TypedTensor::fmax", "Ignores a single NaN and routes tied gradients to the left operand"),
}
SIGN_OPERATIONS = {
    "neg": ("TypedTensor::neg", "Numeric negation, with first-order gradients for differentiable types"),
    "neg_": ("TypedTensor::neg_", "In-place numeric negation"),
    "negative": ("TypedTensor::neg", "Alias for negation"),
    "negative_": ("TypedTensor::neg_", "Alias for in-place negation"),
    "positive": ("TypedTensor::positive", "Numeric tensor alias"),
}
ARITHMETIC = {
    **DIVISION, **ROUNDED_DIVISION, **FLOOR_DIVISION, **MODULO, **COPY_SIGN, **EXTREMA, **SIGN_OPERATIONS,
}
POWERS = {
    f"{op}{suffix}.{overload}": (
        f"TypedTensor::{op}{method}{suffix}",
        "In-place power with autograd recording off" if suffix else
        "Broadcasted power with first-order gradients for differentiable inputs",
    )
    for op in ("pow", "float_power")
    for suffix in ("", "_")
    for overload, method in (
        (("Tensor", ""), ("Scalar", "_scalar")) if suffix else
        (("Tensor_Tensor", ""), ("Tensor_Scalar", "_scalar"), ("Scalar", "_from"))
    )
}
ROOTS = {
    f"{op}{suffix}": (
        f"TypedTensor::{op}{suffix}",
        "In-place operation with autograd recording off" if suffix else
        "Elementwise operation with first-order gradients for differentiable inputs",
    )
    for op in ("square", "sqrt", "rsqrt", "reciprocal")
    for suffix in ("", "_")
}
TRANSCENDENTAL = {
    f"{op}{suffix}": (
        f"TypedTensor::{op}{suffix}",
        "In-place operation with autograd recording off" if suffix else
        "Strided elementwise operation with first-order gradients",
    )
    for op in ("exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos",
               "tan", "sinh", "cosh", "tanh", "sigmoid", "sinc", "deg2rad", "rad2deg")
    for suffix in ("", "_")
}
TRANSCENDENTAL.update({
    f"special_{alias}": (f"TypedTensor::{op}", f"Alias for {op}")
    for alias, op in (("exp2", "exp2"), ("expm1", "expm1"), ("log1p", "log1p"),
                      ("expit", "sigmoid"), ("sinc", "sinc"))
})
MATRIX_PRODUCTS = {
    "matmul": ("TypedTensor::matmul", "Broadcasting across batch axes with matching CPU dtypes"),
    "linalg_matmul": ("TypedTensor::matmul", "Alias for matmul"),
    "mm": ("TypedTensor::mm", "Two matrices"),
    "mv": ("TypedTensor::mv", "Matrix and vector"),
    "bmm": ("TypedTensor::bmm", "Equal-sized batches"),
    "dot": ("TypedTensor::dot", "Vector dot product without conjugation"),
    "vdot": ("TypedTensor::vdot", "Conjugates the first vector"),
    "inner": ("TypedTensor::inner", "Last-axis contraction or scalar multiplication"),
    "outer": ("TypedTensor::outer", "Outer product with elementwise promotion"),
    "ger": ("TypedTensor::outer", "Alias for outer"),
    "tensordot": ("TypedTensor::tensordot", "Explicit paired contraction axes"),
    "_int_mm": ("TypedTensor::int_mm", "I8 matrices with I32 accumulation"),
    "_int_mm.out": ("TypedTensor::int_mm_out", "I8 matrices and a contiguous I32 output of the result shape"),
}
AFFINE_PRODUCTS = {
    f"{op}{suffix}": (
        f"TypedTensor::{op}{suffix}",
        "In-place affine matrix product with autograd recording off" if suffix else
        "Scalar alpha and beta; first-order gradients for supported inputs",
    )
    for op in ("addmm", "addmv", "baddbmm", "addbmm", "addr")
    for suffix in ("", "_")
}

MAPPED = {
    "empty.memory_format": ("TypedTensor::empty", "Contiguous strides; CPU storage is zero-initialized"),
    "empty_strided": ("TypedTensor::empty_strided", "Explicit nonnegative strides; CPU storage is zero-initialized"),
    "zeros": ("TypedTensor::zeros", "Explicit dtype and device"),
    "ones": ("TypedTensor::ones", "Explicit dtype and device"),
    "full": ("TypedTensor::full", "Explicit dtype and device"),
    **{name: ("TypedTensor::full_like", "Independent storage preserving dense stride order")
       for name in ("empty_like", "zeros_like", "ones_like", "full_like")},
    "to.device": ("TypedTensor::to_device_dtype", "Default memory format and CPU-to-Meta transfer"),
    "promote_types": ("DType::promote", "Common dtype without rank precedence"),
    "can_cast": ("DType::can_cast", "Scalar-category casting rule"),
    "result_type.Tensor": ("TypedTensor::result_type", "Rank-zero and dimensioned operands"),
    "result_type.Scalar": ("TypedTensor::result_type_scalar", "Tensor and wrapped scalar promotion"),
    "result_type.Scalar_Tensor": ("TypedTensor::result_type_scalar", "Wrapped scalar and tensor promotion"),
    "result_type.Scalar_Scalar": ("TypedTensor::result_type_scalars", "Two wrapped scalars"),
    "is_floating_point": ("DType::is_floating_point", "F16, BF16, F32, and F64 floating types"),
    "is_complex": ("DType::is_complex", "C32, C64, and C128 complex types"),
    "is_conj": ("TypedTensor::is_conj", "Conjugate view metadata"),
    "complex": ("TypedTensor::complex", "Broadcasting matching F16, F32, or F64 components"),
    "conj": ("TypedTensor::conj", "Lazy conjugation over shared storage"),
    "_conj": ("CpuTensor::conj", "Lazy conjugation over shared storage"),
    "resolve_conj": ("TypedTensor::resolve_conj", "Materializes conjugated values when needed"),
    "conj_physical": ("TypedTensor::conj_physical", "Physical conjugation and backward"),
    "_conj_physical": ("CpuTensor::conj_physical", "Physical conjugation and backward"),
    "conj_physical_": ("CpuTensor::conj_physical_", "Physical conjugation with autograd recording off"),
    "real": ("TypedTensor::real", "Shared real-component view"),
    "imag": ("TypedTensor::imag", "Shared imaginary-component view"),
    "view_as_real": ("TypedTensor::view_as_real", "Interleaved component view of resolved complex values"),
    "view_as_complex": ("TypedTensor::view_as_complex", "Complex view of real pairs with compatible strides"),
    "abs": ("CpuTensor::abs", "Complex magnitude and backward"),
    "to.dtype": ("TypedTensor::to_dtype", "Same-device dtype conversion and default memory format"),
    "add.Tensor": ("TypedTensor::add", "Default alpha with dtype promotion"),
    "add.Scalar": ("TypedTensor::add_scalar", "Wrapped scalar promotion and scaled addition"),
    "add.out": ("TypedTensor::add_scaled_out", "Broadcasting, output casting and resizing, and overlap validation"),
    "add_.Scalar": ("TypedTensor::record_add_scalar_", "Wrapped scalar promotion, including tracked CPU writes through supported views"),
    "sub.Tensor": ("TypedTensor::sub_scaled", "Alpha scaling with dtype promotion"),
    "sub.Scalar": ("TypedTensor::sub_scalar", "Wrapped scalar promotion and alpha scaling"),
    "mul.Tensor": ("TypedTensor::mul", "With dtype promotion"),
    "mul.Scalar": ("TypedTensor::mul_scalar", "Wrapped scalar promotion"),
    "div.Tensor": ("TypedTensor::div", "Integral inputs promote to F32 for true division"),
    "div.Scalar": ("TypedTensor::div_scalar", "Wrapped scalar true division"),
    "detach": ("Tensor::detach", "Shares storage and version counter"),
    "clone": ("Tensor::clone_tensor", "Default preserve memory format"),
    "_version": ("Tensor::version", "Storage-sharing version counter"),
    "requires_grad_": ("Tensor::requires_grad_", "First-order reverse-mode leaf flags"),
    "copy_": ("TypedTensor::record_copy_", "Broadcast and cast values, including tracked CPU writes through supported views"),
    "fill_.Scalar": ("CpuTensor::fill_", "Same-dtype scalar, with autograd recording off"),
    "zero_": ("Tensor::zero_", "With autograd recording off"),
    "add_.Tensor": ("TypedTensor::record_add_", "Broadcast and scale values, including tracked CPU writes through supported views"),
    "matmul.out": ("TypedTensor::matmul_out", "Matching numeric dtype and output resizing"),
    "sum.IntList_out": ("TypedTensor::sum_dims_out", "Axis reduction with a matching output dtype"),
    "transpose_": ("TypedTensor::transpose_", "Metadata and shared versions for untracked tensors and recorded CPU non-leaves"),
    "sub_.Tensor": ("Tensor::sub_scaled_", "Broadcasting and alpha, with autograd recording off"),
    "mul_.Tensor": ("Tensor::mul_", "Broadcasting, with autograd recording off"),
    "div_.Tensor": ("Tensor::div_", "True division, with autograd recording off"),
    "relu_": ("Tensor::relu_", "With autograd recording off"),
    "gelu": ("Tensor::gelu_tanh", "Tanh approximation only"),
    "embedding": ("Tensor::embedding_indices", "I64 index tensor and dense gradients"),
    **INDEXED,
    **ADVANCED_INDEX,
    **INDEXED_REDUCTIONS,
    **QUANTILES,
    **MASKS,
    **COMPARISONS,
    **LOGICAL,
    **BITWISE,
    **SHIFTS,
    **BITWISE_ALIASES,
    **SHIFT_ALIASES,
    **PREDICATES,
    **ARITHMETIC,
    **POWERS,
    **ROOTS,
    **TRANSCENDENTAL,
    **MATRIX_PRODUCTS,
    **AFFINE_PRODUCTS,
    "layer_norm": ("Tensor::layer_norm", "Trailing normalized shape and finite nonnegative epsilon"),
    "relu": ("Tensor::relu", ""),
    **REDUCTIONS,
    **ORDERING,
    "softmax.int": ("Tensor::softmax", "Default dtype"),
    "log_softmax.int": ("Tensor::log_softmax", "Default dtype"),
    **VIEWS,
    "linear": ("nn::Linear::forward", "Contiguous operands"),
    "conv2d": ("Tensor::conv2d", "CHW/NCHW and numeric symmetric padding"),
    "max_pool2d": ("Tensor::max_pool2d", "CHW/NCHW float tensors; values only"),
    "cross_entropy_loss": ("Tensor::cross_entropy", "Rank 1/2, integer labels, unweighted mean"),
}

ALL_DTYPES = {
    "empty.memory_format", "empty_strided", "zeros", "ones", "full", "to.device",
    "empty_like", "zeros_like", "ones_like", "full_like", "mul.Scalar",
    "promote_types", "can_cast", "result_type.Tensor", "result_type.Scalar", "result_type.Scalar_Tensor", "is_floating_point", "to.dtype",
    "is_complex", "is_conj", "conj", "resolve_conj", "conj_physical", "conj_physical_", "real",
    "add.Tensor", "sub.Tensor", "mul.Tensor", "detach", "clone", "_version",
    "copy_", "fill_.Scalar", "zero_",
    "all", "all.dim", "all.dims", "any", "any.dim", "any.dims", "count_nonzero", "count_nonzero.dim_IntList",
} | VIEWS.keys() | INDEXED.keys() | {"index.Tensor", "_unsafe_index.Tensor"} | (
    MASKS.keys() - {"where.Scalar", "masked_scatter", "masked_scatter_", "masked_select_backward"}
) | {op for op in COMPARISONS if op.startswith(("eq", "ne"))} | (
    PREDICATES.keys() - {"equal", "isposinf", "isneginf", "signbit"}
)
META = {
    "empty.memory_format", "empty_strided", "zeros", "ones", "full", "to.device", "to.dtype",
    "empty_like", "zeros_like", "ones_like", "full_like", "sub.Scalar", "mul.Scalar", "div.Scalar",
    "is_conj", "conj", "resolve_conj", "conj_physical", "complex", "real", "imag",
    "view_as_real", "view_as_complex", "add.Tensor", "sub.Tensor", "mul.Tensor", "div.Tensor",
    "sum", "matmul", "detach", "clone", "fill_.Scalar", "zero_", "_version", "requires_grad_",
} | VIEWS.keys() | REDUCTIONS.keys() | ORDERING.keys() | INDEXED.keys() | QUANTILES.keys() | ADVANCED_INDEX.keys() | INDEXED_REDUCTIONS.keys() | (
    MASKS.keys() - {"where", "masked_select", "nonzero", "nonzero_numpy", "argwhere"}
) | COMPARISONS.keys() | LOGICAL.keys() | BITWISE.keys() | SHIFTS.keys() | BITWISE_ALIASES.keys() | SHIFT_ALIASES.keys() | (
    PREDICATES.keys() - {"equal", "allclose", "item", "is_nonzero"}
) | {"result_type.Scalar", "result_type.Scalar_Tensor"} | ARITHMETIC.keys() | POWERS.keys() | ROOTS.keys() | TRANSCENDENTAL.keys() | MATRIX_PRODUCTS.keys() | AFFINE_PRODUCTS.keys()
ALL_EXCEPT_C32 = {
    "div.Tensor", "div.Scalar", "sum", "sum.dim_IntList", "sum_to_size", "prod", "prod.dim_int", "logsumexp",
    "mean", "mean.dim", "cumsum", "cumprod",
    "masked_scatter", "masked_scatter_", "masked_select_backward",
} | (ADVANCED_INDEX.keys() - {"index.Tensor", "_unsafe_index.Tensor"}) | LOGICAL.keys() | {"equal"} | DIVISION.keys()
ORDERED = {
    "amin", "amax", "min", "max", "min.dim", "max.dim", "aminmax", "nansum",
    "cummax", "cummin", "sort", "sort.stable", "argsort", "argsort.stable", "msort",
} | (COMPARISONS.keys() - ALL_DTYPES) | {"isposinf", "isneginf", "signbit"} | EXTREMA.keys()
ORDERED_EXCEPT_BOOL = {
    "argmin", "argmax", "topk", "kthvalue", "median", "median.dim", "nanmedian", "nanmedian.dim",
}
MOMENTS = {
    name for name in REDUCTIONS if name.split(".")[0] in {"var", "std", "var_mean", "std_mean"}
}
REAL_AND_COMPLEX = {
    "div_.Tensor", "logcumsumexp",
}
COMPLEX_ONLY = {"_conj", "_conj_physical", "imag", "view_as_real", "abs"}
REAL_INPUT = {"complex", "view_as_complex"}
ALL_DIFFERENTIABLE = {"requires_grad_", "add_.Tensor", "sub_.Tensor", "mul_.Tensor"}
FLOAT_DTYPES = {
    "relu_", "gelu", "layer_norm", "relu",
    "softmax.int", "log_softmax.int", "linear", "conv2d",
    "max_pool2d", "cross_entropy_loss", "nanmean",
}


def schema_manifest(schemas):
    def argument(item):
        annotation = item.annotation
        return {
            "name": item.name,
            "type": str(item.type),
            "default": getattr(item, "default", None),
            "alias": str(annotation) if annotation is not None else None,
            "writes": annotation.is_write if annotation is not None else False,
        }

    return {
        "pytorch_version": TARGET_VERSION,
        "operators": [
            {
                "id": f"aten::{name}",
                "schema": str(schema),
                "arguments": [argument(item) for item in schema.arguments.flat_all],
                "returns": [argument(item) for item in schema.returns],
            }
            for name, schema in sorted(schemas.items())
        ],
    }


def dispatcher_source(schemas):
    lines = [
        "// Generated by scripts/operator_coverage.py --dispatcher. Do not edit.",
        "",
        "use super::batch2::Kernel as Batch2Op;",
        "use rutorch::TypedTensor;",
        "",
        "pub(super) fn lookup(name: &str) -> Option<super::Kernel> {",
        "    let batch2 = |op| Some(super::Kernel::Batch2(op));",
        "    match name {",
    ]
    # The wheel's public dispatcher also registers generated overloads that
    # are absent from the packaged native YAML inventory.
    generated = {"add.Scalar_out": torch.ops.aten.add.Scalar_out._schema,
                 "sum.out": torch.ops.aten.sum.out._schema}
    base = {name: f"Some(super::Kernel::{variant})" for name, variant in
            (DISPATCHER_OPERATORS | CHECKPOINT3_BATCH1_OPERATORS).items()}
    batch2 = {name: f"batch2(Batch2Op::{variant})"
              for name, variant in CHECKPOINT3_BATCH2_OPERATORS.items()}
    for name, variant in sorted((base | batch2).items()):
        schema = schemas[name] if name in schemas else str(generated[name]).removeprefix("aten::")
        lines.append(f"        // {schema}")
        lines.append(f'        "aten::{name}" => {variant},')
    lines.extend(["        _ => None,", "    }", "}", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="write a row for every native overload")
    parser.add_argument("--manifest", type=Path, help="write the native schema manifest as JSON")
    parser.add_argument("--dispatcher", type=Path, help="generate the Rust checkpoint dispatcher lookup")
    args = parser.parse_args()
    if torch.__version__.split("+", 1)[0] != TARGET_VERSION:
        parser.error(f"expected PyTorch {TARGET_VERSION}, found {torch.__version__}")

    root = Path(torchgen.__file__).parent / "packaged" / "ATen" / "native"
    native = parse_native_yaml(
        str(root / "native_functions.yaml"), str(root / "tags.yaml"), skip_native_fns_gen=True
    )
    schemas = {str(entry.func.name): entry.func for entry in native.native_functions}
    if len(schemas) != len(native.native_functions):
        raise ValueError("Native operator IDs must be unique")
    names = sorted(schemas)
    if args.manifest:
        args.manifest.write_text(json.dumps(schema_manifest(schemas), indent=2) + "\n", encoding="utf-8")
    if args.dispatcher:
        args.dispatcher.write_text(dispatcher_source(schemas), encoding="utf-8")
    unknown = set(MAPPED).difference(names)
    if unknown:
        raise ValueError(f"Coverage entries missing from upstream: {sorted(unknown)}")

    rows = []
    for operator in names:
        if operator in MAPPED:
            api, note = MAPPED[operator]
            if operator in ALL_DTYPES:
                detail = "CPU BOOL, U8, I8, I16, I32, I64, F16, BF16, F32, F64, C32, C64, C128"
            elif operator in ALL_EXCEPT_C32:
                detail = "CPU BOOL, U8, I8, I16, I32, I64, F16, BF16, F32, F64, C64, C128"
            elif operator in QUANTILES:
                detail = "CPU F32 and F64"
            elif operator in {"index_reduce", "index_reduce_"}:
                detail = "CPU integral and real floating types; limited BOOL and complex on higher-rank inputs"
            elif operator in INDEXED_REDUCTIONS:
                detail = "CPU integral and real floating types; BOOL and complex for supported reductions"
            elif operator in BITWISE or operator in BITWISE_ALIASES:
                detail = "CPU BOOL, U8, I8, I16, I32, I64"
            elif operator in SHIFTS or operator in SHIFT_ALIASES:
                detail = "CPU U8, I8, I16, I32, I64"
            elif operator in FLOOR_DIVISION or operator in MODULO:
                detail = "CPU integral and real floating types"
            elif operator in ROUNDED_DIVISION:
                detail = "CPU integral and real floating types; C64 and C128 for true division"
            elif operator in COPY_SIGN:
                detail = "CPU BOOL, integral, and real floating types"
            elif operator in SIGN_OPERATIONS:
                detail = "CPU integral, real floating, and complex types"
            elif operator in POWERS and operator.startswith("float_power"):
                detail = "CPU F64 or C128 result with dtype conversion, or an exact destination dtype for in-place calls"
            elif operator in POWERS:
                detail = "CPU integral, real floating, C64, and C128 results; limited BOOL and C32 scalar special cases"
            elif operator in ROOTS:
                detail = "CPU real floating, C64, and C128; integral and BOOL inputs promote on supported out-of-place calls"
            elif operator in TRANSCENDENTAL:
                if operator.rstrip("_") in {"deg2rad", "rad2deg"}:
                    detail = "CPU real floating types; integral and BOOL inputs promote to F32 on out-of-place calls"
                else:
                    detail = "CPU real floating, C64, and C128; integral and BOOL inputs promote to F32 on out-of-place calls"
            elif operator in MATRIX_PRODUCTS or operator in AFFINE_PRODUCTS:
                if operator.startswith("_int_mm"):
                    detail = "CPU I8 inputs and I32 result"
                elif operator in {"outer", "ger"}:
                    detail = "CPU all thirteen supported dtypes"
                elif operator in {"addr", "addr_"}:
                    detail = "CPU BOOL, integral, real floating, C64, and C128"
                else:
                    detail = "CPU integral, real floating, C64, and C128; scalar inner uses general multiplication"
            elif operator in {"where.Scalar", "result_type.Scalar_Scalar"}:
                detail = "CPU BOOL, I64, F32, C64"
            elif operator in ORDERED:
                detail = "CPU BOOL, U8, I8, I16, I32, I64, F16, BF16, F32, F64"
            elif operator in ORDERED_EXCEPT_BOOL:
                detail = "CPU U8, I8, I16, I32, I64, F16, BF16, F32, F64"
            elif operator in MOMENTS:
                detail = "CPU F16, BF16, F32, F64, C32, C64, C128; C32 forward only"
            elif operator in ALL_DIFFERENTIABLE:
                detail = "CPU F16, BF16, F32, F64, C32, C64, C128"
            elif operator in REAL_AND_COMPLEX:
                detail = "CPU F16, BF16, F32, F64, C64, C128"
            elif operator in COMPLEX_ONLY:
                detail = "CPU C32, C64, C128"
            elif operator in REAL_INPUT:
                detail = "CPU F16, F32, F64 inputs"
            elif operator in FLOAT_DTYPES:
                detail = "CPU F16, BF16, F32, F64"
            else:
                detail = "CPU F32"
            detail += f". {note}" if note else ""
            if operator in META:
                detail += ". Supports Meta metadata for the corresponding operation"
            rows.append((f"aten::{operator}", "partial", api, detail))
        else:
            rows.append((f"aten::{operator}", "unmapped", "", ""))
    counts = Counter(status for _, status, _, _ in rows)
    print(
        f"PyTorch {TARGET_VERSION}: {len(rows)} native overloads. "
        f"{counts['partial']} partially mapped; {counts['unmapped']} unmapped."
    )
    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(("operator", "status", "rutorch_api", "scope"))
            writer.writerows(rows)


if __name__ == "__main__":
    main()
