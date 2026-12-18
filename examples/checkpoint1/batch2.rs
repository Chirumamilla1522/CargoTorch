use rutorch::{DType, IndexedReduction, ScalarValue, TypedTensor};

use super::{
    optional_dtype,
    wire::{flag, list, message, optional, parse, scalar, split},
    Binary, DispatchOutput, Session, Unary,
};

type Tensor = TypedTensor;
type Result<T = Tensor> = rutorch::Result<T>;
type Pair = (Tensor, Tensor);
type Triple = fn(&Tensor, &Tensor, &Tensor) -> Result;
type DimIndex = fn(&Tensor, isize, &Tensor) -> Result;
type IndexWrite = fn(&Tensor, isize, &Tensor, &Tensor) -> Result;
type IndexValue = fn(&Tensor, isize, &Tensor, ScalarValue) -> Result;
type MaskScalar = fn(&Tensor, &Tensor, ScalarValue) -> Result;
type Dim = fn(&Tensor, isize) -> Result;
type DimPair = fn(&Tensor, isize) -> Result<Pair>;
type DimFlagPair = fn(&Tensor, isize, bool) -> Result<Pair>;
type Scan = fn(&Tensor, isize, Option<DType>) -> Result;
type Join = fn(&[Tensor], isize) -> Result;
type Many = fn(&Tensor) -> Result<Vec<Tensor>>;
type ManyDim = fn(&Tensor, isize) -> Result<Vec<Tensor>>;
type Partition = fn(&Tensor, usize, isize) -> Result<Vec<Tensor>>;

pub(super) enum Kernel {
    Index,
    IndexPut,
    IndexPutInPlace,
    Put,
    PutInPlace,
    TakeAlong,
    IndexAdd,
    ScatterReduce,
    ScatterReduceInPlace,
    IndexReduce,
    WhereScalarOther,
    WhereScalarSelf,
    WhereScalar,
    MaskedFillInPlace,
    MaskedScatterInPlace,
    NonzeroStatic,
    Sort,
    SortStable,
    Argsort,
    ArgsortStable,
    Topk,
    Kthvalue,
    AsStrided,
    Narrow,
    Flatten,
    Diagonal,
    Unfold,
    Movedim,
    Squeeze,
    SqueezeDims,
    SplitSizes,
    TensorSplitIndices,
    Unary(Unary),
    Binary(Binary),
    Triple(Triple),
    DimIndex(DimIndex),
    IndexWrite(IndexWrite),
    IndexValue(IndexValue),
    MaskScalar(MaskScalar),
    Dim(Dim),
    DimPair(DimPair),
    DimFlagPair(DimFlagPair),
    Scan(Scan),
    Join(Join),
    Many(Many),
    ManyDim(ManyDim),
    Partition(Partition),
}

pub(super) fn evaluate<'a>(
    session: &Session,
    kernel: Kernel,
    args: &[&'a str],
) -> std::result::Result<DispatchOutput<'a>, String> {
    let tensor = |id| session.tensor(id);
    let indices = |ids| {
        split(ids)
            .map(|id| {
                if id == "-" {
                    Ok(None)
                } else {
                    tensor(id).map(Some)
                }
            })
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    let result = match (kernel, args) {
        (Kernel::Index, [input, ids]) => tensor(input)?.index(&indices(ids)?),
        (Kernel::IndexPut, [input, ids, source, accumulate]) => {
            tensor(input)?.index_put(&indices(ids)?, tensor(source)?, flag(accumulate)?)
        }
        (Kernel::IndexPutInPlace, [input, ids, source, accumulate]) => {
            let result =
                tensor(input)?.index_put_(&indices(ids)?, tensor(source)?, flag(accumulate)?);
            return written(input, result);
        }
        (Kernel::Put, [input, index, source, accumulate]) => {
            tensor(input)?.put(tensor(index)?, tensor(source)?, flag(accumulate)?)
        }
        (Kernel::PutInPlace, [input, index, source, accumulate]) => {
            let result = tensor(input)?.put_(tensor(index)?, tensor(source)?, flag(accumulate)?);
            return written(input, result);
        }
        (Kernel::TakeAlong, [input, index, dim]) => {
            tensor(input)?.take_along_dim(tensor(index)?, optional(dim, parse)?)
        }
        (Kernel::IndexAdd, [input, dim, index, source, alpha]) => {
            tensor(input)?.index_add(parse(dim)?, tensor(index)?, tensor(source)?, scalar(alpha)?)
        }
        (Kernel::ScatterReduce, [input, dim, index, source, op, include_self]) => tensor(input)?
            .scatter_reduce(
                parse(dim)?,
                tensor(index)?,
                tensor(source)?,
                reduction(op)?,
                flag(include_self)?,
            ),
        (Kernel::ScatterReduceInPlace, [input, dim, index, source, op, include_self]) => {
            let result = tensor(input)?.scatter_reduce_(
                parse(dim)?,
                tensor(index)?,
                tensor(source)?,
                reduction(op)?,
                flag(include_self)?,
            );
            return written(input, result);
        }
        (Kernel::IndexReduce, [input, dim, index, source, op, include_self]) => tensor(input)?
            .index_reduce(
                parse(dim)?,
                tensor(index)?,
                tensor(source)?,
                reduction(op)?,
                flag(include_self)?,
            ),
        (Kernel::WhereScalarOther, [input, left, right]) => {
            tensor(input)?.where_scalar_other(tensor(left)?, scalar(right)?)
        }
        (Kernel::WhereScalarSelf, [input, left, right]) => {
            tensor(input)?.where_scalar_self(scalar(left)?, tensor(right)?)
        }
        (Kernel::WhereScalar, [input, left, right]) => {
            tensor(input)?.where_scalar(scalar(left)?, scalar(right)?)
        }
        (Kernel::MaskedFillInPlace, [input, mask, value]) => {
            return written(
                input,
                tensor(input)?.masked_fill_(tensor(mask)?, scalar(value)?),
            )
        }
        (Kernel::MaskedScatterInPlace, [input, mask, source]) => {
            return written(
                input,
                tensor(input)?.masked_scatter_(tensor(mask)?, tensor(source)?),
            )
        }
        (Kernel::NonzeroStatic, [input, size, fill]) => {
            tensor(input)?.nonzero_static(parse(size)?, parse(fill)?)
        }
        (Kernel::Sort, [input, dim, descending]) => {
            return paired(tensor(input)?.sort(parse(dim)?, flag(descending)?, false))
        }
        (Kernel::SortStable, [input, dim, descending, stable]) => {
            return paired(tensor(input)?.sort(parse(dim)?, flag(descending)?, flag(stable)?))
        }
        (Kernel::Argsort, [input, dim, descending]) => {
            tensor(input)?.argsort(parse(dim)?, flag(descending)?, false)
        }
        (Kernel::ArgsortStable, [input, dim, descending, stable]) => {
            tensor(input)?.argsort(parse(dim)?, flag(descending)?, flag(stable)?)
        }
        (Kernel::Topk, [input, k, dim, largest, sorted]) => {
            return paired(tensor(input)?.topk(
                parse(k)?,
                parse(dim)?,
                flag(largest)?,
                flag(sorted)?,
            ))
        }
        (Kernel::Kthvalue, [input, k, dim, keepdim]) => {
            return paired(tensor(input)?.kthvalue(parse(k)?, parse(dim)?, flag(keepdim)?))
        }
        (Kernel::AsStrided, [input, shape, strides, offset]) => {
            tensor(input)?.as_strided(&list(shape)?, &list(strides)?, optional(offset, parse)?)
        }
        (Kernel::Narrow, [input, dim, start, len]) => {
            tensor(input)?.narrow(parse(dim)?, parse(start)?, parse(len)?)
        }
        (Kernel::Flatten, [input, start, end]) => {
            tensor(input)?.flatten(parse(start)?, parse(end)?)
        }
        (Kernel::Diagonal, [input, offset, dim1, dim2]) => {
            tensor(input)?.diagonal(parse(offset)?, parse(dim1)?, parse(dim2)?)
        }
        (Kernel::Unfold, [input, dim, size, step]) => {
            tensor(input)?.unfold(parse(dim)?, parse(size)?, parse(step)?)
        }
        (Kernel::Movedim, [input, from, to]) => tensor(input)?.movedim(&list(from)?, &list(to)?),
        (Kernel::Squeeze, [input]) => Ok(tensor(input)?.squeeze()),
        (Kernel::SqueezeDims, [input, dims]) => tensor(input)?.squeeze_dims(&list(dims)?),
        (Kernel::SplitSizes, [input, sizes, dim]) => {
            return many(tensor(input)?.split_with_sizes(&list(sizes)?, parse(dim)?))
        }
        (Kernel::TensorSplitIndices, [input, cuts, dim]) => {
            return many(tensor(input)?.tensor_split_at(&list(cuts)?, parse(dim)?))
        }
        (Kernel::Unary(apply), [input]) => apply(tensor(input)?),
        (Kernel::Binary(apply), [input, other]) => apply(tensor(input)?, tensor(other)?),
        (Kernel::Triple(apply), [input, left, right]) => {
            apply(tensor(input)?, tensor(left)?, tensor(right)?)
        }
        (Kernel::DimIndex(apply), [input, dim, index]) => {
            apply(tensor(input)?, parse(dim)?, tensor(index)?)
        }
        (Kernel::IndexWrite(apply), [input, dim, index, source]) => {
            apply(tensor(input)?, parse(dim)?, tensor(index)?, tensor(source)?)
        }
        (Kernel::IndexValue(apply), [input, dim, index, value]) => {
            apply(tensor(input)?, parse(dim)?, tensor(index)?, scalar(value)?)
        }
        (Kernel::MaskScalar(apply), [input, mask, value]) => {
            apply(tensor(input)?, tensor(mask)?, scalar(value)?)
        }
        (Kernel::Dim(apply), [input, dim]) => apply(tensor(input)?, parse(dim)?),
        (Kernel::DimPair(apply), [input, dim]) => {
            return paired(apply(tensor(input)?, parse(dim)?))
        }
        (Kernel::DimFlagPair(apply), [input, dim, keepdim]) => {
            return paired(apply(tensor(input)?, parse(dim)?, flag(keepdim)?))
        }
        (Kernel::Scan(apply), [input, dim, kind @ ..]) => {
            apply(tensor(input)?, parse(dim)?, optional_dtype(kind)?)
        }
        (Kernel::Join(apply), [inputs, dim]) => {
            let inputs = split(inputs)
                .map(|id| tensor(id).cloned())
                .collect::<std::result::Result<Vec<_>, _>>()?;
            apply(&inputs, parse(dim)?)
        }
        (Kernel::Many(apply), [input]) => return many(apply(tensor(input)?)),
        (Kernel::ManyDim(apply), [input, dim]) => return many(apply(tensor(input)?, parse(dim)?)),
        (Kernel::Partition(apply), [input, size, dim]) => {
            return many(apply(tensor(input)?, parse(size)?, parse(dim)?))
        }
        _ => return Err("invalid operator arguments".into()),
    };
    result.map(DispatchOutput::New).map_err(message)
}

fn paired(result: Result<Pair>) -> std::result::Result<DispatchOutput<'static>, String> {
    many(result.map(|(values, indices)| vec![values, indices]))
}

fn many(result: Result<Vec<Tensor>>) -> std::result::Result<DispatchOutput<'static>, String> {
    result.map(DispatchOutput::Many).map_err(message)
}

fn written(id: &str, result: Result<()>) -> std::result::Result<DispatchOutput<'_>, String> {
    result
        .map(|()| DispatchOutput::Existing(id))
        .map_err(message)
}

fn reduction(name: &str) -> std::result::Result<IndexedReduction, String> {
    match name {
        "sum" => Ok(IndexedReduction::Sum),
        "prod" => Ok(IndexedReduction::Product),
        "mean" => Ok(IndexedReduction::Mean),
        "amin" => Ok(IndexedReduction::Min),
        "amax" => Ok(IndexedReduction::Max),
        _ => Err(format!("invalid indexed reduction {name:?}")),
    }
}
