use std::rc::Rc;

use crate::{DType, FloatElement, NumericElement, NumericMath, Result, ScalarValue, TensorElement};

use super::{reduction::ReductionPlan, CpuTensor, Edge, SavedVersion};

#[derive(Clone, Copy)]
pub(super) struct MomentOptions {
    pub correction: f64,
    pub standard_deviation: bool,
    pub with_mean: bool,
    pub global_backward: bool,
}

#[derive(Clone, Copy, Default)]
struct Moments {
    mean: [f64; 2],
    squared_deviations: [f64; 2],
    count: usize,
}

impl Moments {
    fn update(&mut self, value: ScalarValue) {
        self.count += 1;
        let data = components(value);
        for (i, &value) in data.iter().enumerate() {
            let delta = value - self.mean[i];
            self.mean[i] += delta / self.count as f64;
            self.squared_deviations[i] += delta * (value - self.mean[i]);
        }
    }
}

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn moment_reduce<R: FloatElement>(
        &self,
        plan: ReductionPlan,
        options: MomentOptions,
    ) -> Result<(CpuTensor<R>, Option<Self>)> {
        plan.check_capacity(std::mem::size_of::<Moments>())?;
        let plan = Rc::new(plan);
        let input = self.data();
        let mut moments = vec![Moments::default(); plan.len];
        if !options.with_mean && plan.len == 1 && matches!(R::DTYPE, DType::F32 | DType::F64) {
            // The single-output CPU kernel computes squared deviations from
            // a mean rounded to the input's floating-point precision.
            let count = input.len();
            let mean = components(reduction_means(&input, &plan)[0].to_scalar());
            let mut squared_deviations = [0.0; 2];
            for &value in input.iter() {
                for (i, value) in components(value.to_scalar()).into_iter().enumerate() {
                    let delta = value - mean[i];
                    squared_deviations[i] += delta * delta;
                }
            }
            moments[0] = Moments {
                mean,
                squared_deviations,
                count,
            };
        } else {
            for (i, &value) in input.iter().enumerate() {
                moments[plan.lane(i)].update(value.to_scalar());
            }
        }
        let complex = T::DTYPE.is_complex();
        let results: Rc<[R]> = moments
            .iter()
            .map(|moment| {
                if moment.count == 0 {
                    return R::from_f64(f64::NAN);
                }
                let dof = moment.count as f64 - options.correction;
                let divisor = if dof > 0.0 { dof } else { 0.0 };
                let [re, im] = moment.squared_deviations.map(|sum| sum / divisor);
                let variance = if complex {
                    // Complex variance sums two already-rounded real variances.
                    (R::from_f64(re) + R::from_f64(im)).into()
                } else {
                    re
                };
                R::from_f64(if options.standard_deviation {
                    variance.sqrt()
                } else {
                    variance
                })
            })
            .collect();

        let mean = options.with_mean.then(|| {
            let values = moments
                .into_iter()
                .map(|moment| {
                    let [re, im] = if moment.count == 0 {
                        [f64::NAN; 2]
                    } else {
                        moment.mean
                    };
                    T::from_scalar(ScalarValue::Complex { re, im })
                })
                .collect();
            let mean_plan = plan.clone();
            let input_len = self.numel();
            let edge = if T::DTYPE == DType::C32 {
                Edge::unsupported(
                    self,
                    "CPU complex32 division is unsupported in variance mean backward",
                )
            } else {
                Edge::new(self, move |gradient| {
                    let count = T::OpMath::from_f64(mean_plan.width as f64);
                    (0..input_len)
                        .map(|i| T::from_opmath(gradient[mean_plan.lane(i)].to_opmath() / count))
                        .collect()
                })
            };
            Self::operation(values, plan.shape.clone(), vec![edge])
        });

        let saved = results.clone();
        let input = self.clone();
        let input_plan = plan.clone();
        let edge = if T::DTYPE == DType::C32 {
            Edge::unsupported(
                self,
                "CPU complex32 sum is unsupported in variance backward",
            )
        } else {
            Edge::cast(self, move |gradient: &[R]| {
                let values = input.data();
                let means = reduction_means(&values, &input_plan);
                let dof = input_plan.width as f64 - options.correction;
                values
                    .iter()
                    .enumerate()
                    .map(|(i, &value)| {
                        let lane = input_plan.lane(i);
                        let upstream = gradient[lane];
                        let gvar = if options.standard_deviation {
                            if saved[lane] == R::ZERO {
                                R::ZERO
                            } else {
                                upstream / (R::from_f64(2.0) * saved[lane])
                            }
                        } else {
                            upstream
                        };
                        let gvar = T::OpMath::from_f64(gvar.into());
                        let value = value.to_opmath();
                        let mean = means[lane];
                        let derivative = if options.global_backward && dof <= 0.0 {
                            T::OpMath::from_f64(if value == mean {
                                f64::NAN
                            } else {
                                f64::INFINITY
                            }) * gvar
                        } else {
                            (T::OpMath::from_f64(2.0 / dof) * gvar) * (value - mean)
                        };
                        T::from_opmath(derivative)
                    })
                    .collect()
            })
            .saving_versions(&[&SavedVersion::new(&self.0.storage)])
        };
        let result = if options.standard_deviation {
            CpuTensor::operation_saving_output(results, plan.shape.clone(), edge)
        } else {
            CpuTensor::operation(results, plan.shape.clone(), vec![edge])
        };
        Ok((result, mean))
    }
}

fn reduction_means<T: NumericElement>(input: &[T], plan: &ReductionPlan) -> Vec<T::OpMath> {
    let mut sums = vec![T::OpMath::ZERO; plan.len];
    for (i, &value) in input.iter().enumerate() {
        sums[plan.lane(i)] += value.to_opmath();
    }
    let count = T::OpMath::from_f64(plan.width as f64);
    sums.iter_mut()
        .for_each(|sum| *sum = T::from_opmath(*sum / count).to_opmath());
    sums
}

fn components(value: ScalarValue) -> [f64; 2] {
    match value {
        ScalarValue::Float(value) => [value, 0.0],
        ScalarValue::Complex { re, im } => [re, im],
        _ => unreachable!("moments require floating-point or complex values"),
    }
}
