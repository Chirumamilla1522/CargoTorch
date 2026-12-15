use std::cmp::Ordering;
use std::rc::Rc;

use crate::{is_grad_enabled, ScalarValue, TensorElement};

use super::{
    axis::AxisLanes, layout::Layout, reduction::is_nan, CpuTensor, Edge, SavedVersion, Storage,
};

#[derive(Clone, Copy)]
pub(super) enum OrderOp {
    Sort {
        descending: bool,
        stable: bool,
    },
    TopK {
        count: usize,
        largest: bool,
        sorted: bool,
    },
    Kth {
        rank: usize,
    },
    Median {
        ignore_nan: bool,
    },
    Cumulative {
        largest: bool,
    },
}

pub(super) fn compare<T: TensorElement>(left: T, right: T) -> Ordering {
    match (left.to_scalar(), right.to_scalar()) {
        (ScalarValue::Float(left), ScalarValue::Float(right)) => left
            .partial_cmp(&right)
            .unwrap_or_else(|| left.is_nan().cmp(&right.is_nan())),
        (left, right) => left.integer().cmp(&right.integer()),
    }
}

impl<T: TensorElement> CpuTensor<T> {
    pub(super) fn order_along_axis(
        &self,
        lanes: AxisLanes,
        layout: Layout,
        output_width: usize,
        op: OrderOp,
    ) -> (Self, CpuTensor<i64>) {
        let input = self.data();
        let mut values = vec![T::ZERO; layout.len];
        let mut indices = vec![0i64; layout.len];
        let mut selected = (is_grad_enabled() && self.requires_grad()).then(|| vec![0; layout.len]);

        if layout.len != 0 {
            let mut candidates = Vec::with_capacity(lanes.width);
            for lane in lanes.lanes() {
                candidates.clear();
                candidates.extend(lanes.positions(lane, lanes.width).enumerate());
                choose_indices(&mut candidates, &input, op);
                for (output, &(axis_index, position)) in
                    lanes.positions(lane, output_width).zip(&candidates)
                {
                    let storage_index = layout.position(output);
                    values[storage_index] = input[position];
                    indices[storage_index] = axis_index as i64;
                    if let Some(selected) = &mut selected {
                        selected[output] = position;
                    }
                }
            }
        }

        let indices = CpuTensor::storage_node(
            Storage::new(indices.into()),
            layout.clone(),
            false,
            None,
            Vec::new(),
        );
        let size = self.numel();
        let cumulative = matches!(op, OrderOp::Cumulative { .. });
        let edges = selected
            .map(|selected| {
                let mut edge = Edge::new(self, move |gradient| {
                    if cumulative {
                        let mut result = vec![T::OpMath::ZERO; size];
                        for (&position, &grad) in selected.iter().zip(gradient) {
                            result[position] = result[position].accumulate(grad.to_opmath());
                        }
                        result.into_iter().map(T::from_opmath).collect()
                    } else {
                        let mut result = vec![T::ZERO; size];
                        for (&position, &grad) in selected.iter().zip(gradient) {
                            result[position] = grad;
                        }
                        result
                    }
                });
                edge.save_version(SavedVersion::new(&indices.0.storage));
                if cumulative {
                    edge.save_version(SavedVersion::new(&self.0.storage));
                }
                edge
            })
            .into_iter()
            .collect();
        let values = Self::operation_with_layout(values.into(), layout, edges);
        (values, indices)
    }

    pub(super) fn median_all(&self, ignore_nan: bool) -> Self {
        let input = self.data();
        let value = if input.is_empty() {
            T::from_scalar(ScalarValue::Float(f64::NAN))
        } else {
            let mut candidates: Vec<_> = (0..input.len()).map(|i| (i, i)).collect();
            choose_indices(&mut candidates, &input, OrderOp::Median { ignore_nan });
            input[candidates[0].1]
        };
        let original = self.clone();
        let edge = Edge::new(self, move |gradient| {
            let input = original.data();
            let is_selected = |element| element == value || (is_nan(element) && is_nan(value));
            let count = input.iter().filter(|&&item| is_selected(item)).count();
            if count == 0 {
                return vec![T::ZERO; input.len()];
            }
            let fraction = gradient[0].divide_count(count);
            input
                .iter()
                .map(|&x| if is_selected(x) { fraction } else { T::ZERO })
                .collect()
        })
        .saving(&[self]);
        Self::operation_saving_output(Rc::from([value]), Vec::new(), edge)
    }
}

fn choose_indices<T: TensorElement>(candidates: &mut [(usize, usize)], input: &[T], op: OrderOp) {
    let order =
        |&left: &(usize, usize), &right: &(usize, usize)| compare(input[left.1], input[right.1]);
    match op {
        OrderOp::Sort { descending, stable } => {
            let compare = |left: &(usize, usize), right: &(usize, usize)| {
                if descending {
                    order(right, left)
                } else {
                    order(left, right)
                }
            };
            if stable {
                candidates.sort_by(compare);
            } else {
                candidates.sort_unstable_by(compare);
            }
        }
        OrderOp::TopK {
            count,
            largest,
            sorted,
        } => {
            let compare = |left: &(usize, usize), right: &(usize, usize)| {
                let by_value = if largest {
                    order(right, left)
                } else {
                    order(left, right)
                };
                by_value.then(left.0.cmp(&right.0))
            };
            let count = count.max(1);
            if count < candidates.len() {
                candidates.select_nth_unstable_by(count, compare);
            }
            if sorted {
                candidates[..count].sort_unstable_by(compare);
            }
        }
        OrderOp::Kth { rank } => {
            kth_partition(candidates, rank - 1, order);
            candidates.swap(0, rank - 1);
        }
        OrderOp::Median { ignore_nan } => {
            let non_nan = if ignore_nan {
                candidates
                    .iter()
                    .filter(|entry| !is_nan(input[entry.1]))
                    .count()
            } else {
                if let Some(first) = candidates.iter().position(|entry| is_nan(input[entry.1])) {
                    candidates.swap(0, first);
                    return;
                }
                candidates.len()
            };
            let rank = non_nan.saturating_sub(1) / 2;
            candidates.select_nth_unstable_by(rank, |left, right| {
                order(left, right).then(left.0.cmp(&right.0))
            });
            candidates.swap(0, rank);
        }
        OrderOp::Cumulative { largest } => {
            let mut best = candidates[0];
            for current in candidates {
                let preferred = if largest {
                    order(current, &best).is_ge()
                } else {
                    order(current, &best).is_le()
                };
                if is_nan(input[current.1]) || (!is_nan(input[best.1]) && preferred) {
                    best = *current;
                }
                *current = best;
            }
        }
    }
}

// The CPU kthvalue kernel uses a median-of-three partition. Keeping the
// swaps coupled to the indices preserves its choices when values are tied.
fn kth_partition<T>(items: &mut [T], rank: usize, compare: impl Fn(&T, &T) -> Ordering) {
    let mut left = 0;
    let mut right = items.len() - 1;
    while left < right {
        if right == left + 1 {
            if compare(&items[left], &items[right]).is_gt() {
                items.swap(left, right);
            }
            return;
        }

        items.swap(left + (right - left) / 2, left + 1);
        for (a, b) in [(left + 1, right), (left, right), (left + 1, left)] {
            if compare(&items[a], &items[b]).is_gt() {
                items.swap(a, b);
            }
        }

        let mut lower = left + 1;
        let mut upper = right;
        loop {
            lower += 1;
            while compare(&items[left], &items[lower]).is_gt() {
                lower += 1;
            }
            upper -= 1;
            while compare(&items[upper], &items[left]).is_gt() {
                upper -= 1;
            }
            if upper < lower {
                break;
            }
            items.swap(lower, upper);
        }
        items.swap(left, upper);
        match rank.cmp(&upper) {
            Ordering::Less => right = upper - 1,
            Ordering::Greater => left = lower,
            Ordering::Equal => return,
        }
    }
}
