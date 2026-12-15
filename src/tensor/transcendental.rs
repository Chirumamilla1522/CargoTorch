use std::f64::consts::{LN_10, LN_2, PI};

use crate::{Complex, DType, NumericElement, NumericMath, ScalarValue, TensorElement};

use super::{arithmetic::multiply_scalar, layout::Layout, unary::UnarySaved, CpuTensor};

#[derive(Clone, Copy)]
pub(super) enum Transcendental {
    Exp,
    Exp2,
    Expm1,
    Log,
    Log2,
    Log10,
    Log1p,
    Sin,
    Cos,
    Tan,
    Sinh,
    Cosh,
    Tanh,
    Sigmoid,
    Sinc,
    Deg2rad,
    Rad2deg,
}

impl Transcendental {
    pub fn saved(self) -> UnarySaved {
        match self {
            Self::Exp | Self::Exp2 | Self::Expm1 | Self::Tan | Self::Tanh | Self::Sigmoid => {
                UnarySaved::Output
            }
            Self::Deg2rad | Self::Rad2deg => UnarySaved::Neither,
            _ => UnarySaved::Input,
        }
    }

    pub fn real_only(self) -> bool {
        matches!(self, Self::Deg2rad | Self::Rad2deg)
    }

    fn gradient<T: NumericElement<OpMath: TranscendentalMath>>(self, grad: T, saved: T) -> T {
        let evaluate = |op| T::from_opmath(T::OpMath::evaluate(saved.to_opmath(), op));
        let scale = |value, factor| multiply_scalar(value, ScalarValue::Float(factor));
        match self {
            Self::Exp => grad * saved.conjugate(),
            Self::Exp2 => scale(grad * saved.conjugate(), LN_2),
            Self::Expm1 => grad * (saved.conjugate() + T::ONE),
            Self::Log => grad / saved.conjugate(),
            Self::Log2 => grad / scale(saved.conjugate(), LN_2),
            Self::Log10 => grad / scale(saved.conjugate(), LN_10),
            Self::Log1p => grad / (saved + T::ONE).conjugate(),
            Self::Sin => grad * evaluate(Self::Cos).conjugate(),
            Self::Cos => grad * -evaluate(Self::Sin).conjugate(),
            Self::Tan => grad * (T::ONE + saved * saved).conjugate(),
            Self::Sinh => grad * evaluate(Self::Cosh).conjugate(),
            Self::Cosh => grad * evaluate(Self::Sinh).conjugate(),
            Self::Tanh => {
                let y = saved.to_opmath();
                T::from_opmath(grad.to_opmath() * (T::OpMath::ONE - y * y).conjugate())
            }
            Self::Sigmoid if T::DTYPE == DType::BF16 => {
                let y = saved.to_opmath();
                T::from_opmath(grad.to_opmath() * (T::OpMath::ONE - y) * y)
            }
            Self::Sigmoid if T::DTYPE.is_complex() => grad * ((T::ONE - saved) * saved).conjugate(),
            Self::Sigmoid => grad * (T::ONE - saved) * saved,
            Self::Sinc => {
                let denominator = scale(saved * saved, PI);
                if denominator == T::ZERO {
                    T::ZERO
                } else {
                    let angle = scale(saved, PI);
                    let arg = angle.to_opmath();
                    let sin = T::from_opmath(arg.evaluate(Self::Sin));
                    let cos = T::from_opmath(arg.evaluate(Self::Cos));
                    grad * ((angle * cos - sin) / denominator).conjugate()
                }
            }
            Self::Deg2rad => scale(grad, PI / 180.0),
            Self::Rad2deg => scale(grad, 180.0 / PI),
        }
    }
}

pub(super) trait TranscendentalMath: NumericMath {
    fn evaluate(self, op: Transcendental) -> Self;
}

macro_rules! real_math {
    ($type:ty) => {
        impl TranscendentalMath for $type {
            fn evaluate(self, op: Transcendental) -> Self {
                use Transcendental::*;
                match op {
                    Exp => self.exp(),
                    Exp2 => self.exp2(),
                    Expm1 => self.exp_m1(),
                    Log => self.ln(),
                    Log2 => self.log2(),
                    Log10 => self.log10(),
                    Log1p => self.ln_1p(),
                    Sin => self.sin(),
                    Cos => self.cos(),
                    Tan => self.tan(),
                    Sinh => self.sinh(),
                    Cosh => self.cosh(),
                    Tanh => self.tanh(),
                    Sigmoid => 1.0 / (1.0 + (-self).exp()),
                    Sinc if self == 0.0 => 1.0,
                    Sinc => {
                        let angle = self * (PI as Self);
                        angle.sin() / angle
                    }
                    Deg2rad => self * ((PI / 180.0) as Self),
                    Rad2deg => self * ((180.0 / PI) as Self),
                }
            }
        }
    };
}

real_math!(f32);
real_math!(f64);

macro_rules! complex_math {
    ($type:ty) => {
        impl TranscendentalMath for Complex<$type> {
            fn evaluate(self, op: Transcendental) -> Self {
                use Transcendental::*;
                let Self { re, im } = self;
                match op {
                    Exp if re.is_infinite() && !im.is_finite() => {
                        if re.is_sign_negative() {
                            Self::ZERO
                        } else {
                            Self::new(re, <$type>::NAN)
                        }
                    }
                    Exp => self.exp(),
                    Exp2 => Self::new(re * (LN_2 as $type), im * (LN_2 as $type)).evaluate(Exp),
                    Expm1 => {
                        let half_sine = (im * 0.5).sin();
                        Self::new(
                            re.exp_m1() * im.cos() - 2.0 * half_sine * half_sine,
                            re.exp() * im.sin(),
                        )
                    }
                    Log => self.ln(),
                    Log2 => self.ln() / Self::from_f64(LN_2),
                    Log10 => {
                        let value = self.ln();
                        Self::new(value.re / (LN_10 as $type), value.im / (LN_10 as $type))
                    }
                    Log1p => {
                        #[cfg(not(target_vendor = "apple"))]
                        {
                            let shifted = Self::new(1.0 + re, im);
                            if shifted == Self::ONE {
                                self
                            } else {
                                let difference = Self::new(shifted.re - 1.0, im);
                                let log = shifted.ln();
                                if difference == self {
                                    log
                                } else {
                                    log * (self / difference)
                                }
                            }
                        }
                        #[cfg(target_vendor = "apple")]
                        {
                            let shifted = 1.0 + re;
                            let angle = im.atan2(shifted);
                            let log_magnitude = if re.hypot(im) < 0.5 {
                                let magnitude_squared_minus_one = re * (2.0 + re) + im * im;
                                if magnitude_squared_minus_one == 0.0 {
                                    re
                                } else {
                                    0.5 * magnitude_squared_minus_one.ln_1p()
                                }
                            } else {
                                shifted.hypot(im).ln()
                            };
                            Self::new(log_magnitude, angle)
                        }
                    }
                    Sin | Tan => {
                        let rotated = Self::new(-im, re);
                        let value = rotated.evaluate(if matches!(op, Sin) { Sinh } else { Tanh });
                        Self::new(value.im, -value.re)
                    }
                    Cos => Self::new(-im, re).evaluate(Cosh),
                    Sinh | Cosh if im == 0.0 && !re.is_finite() => {
                        let real = if matches!(op, Sinh) { re } else { re.abs() };
                        Self::new(real, im)
                    }
                    Sinh | Cosh if !im.is_finite() => {
                        let nan = <$type>::NAN;
                        if matches!(op, Sinh) {
                            Self::new(
                                if re.is_infinite() || re == 0.0 {
                                    re
                                } else {
                                    nan
                                },
                                nan,
                            )
                        } else if re.is_infinite() {
                            Self::new(re.abs(), nan)
                        } else {
                            Self::new(nan, if re == 0.0 { re } else { nan })
                        }
                    }
                    Sinh => Self::new(re.sinh() * im.cos(), re.cosh() * im.sin()),
                    Cosh => Self::new(re.cosh() * im.cos(), re.sinh() * im.sin()),
                    Tanh if !im.is_finite() && !re.is_infinite() => {
                        Self::new(<$type>::NAN, <$type>::NAN)
                    }
                    Tanh if re.is_infinite() && !im.is_finite() => {
                        Self::new((1.0 as $type).copysign(re), 0.0)
                    }
                    Tanh if im == 0.0 => Self::new(re.tanh(), im),
                    Tanh => {
                        let (sin, cos) = im.sin_cos();
                        if re.abs() > 1.0 {
                            // Rescale the double-angle formula to avoid growing exponentials.
                            let t = (-2.0 * re.abs()).exp();
                            let denominator = 1.0 + t * t + 2.0 * t * (cos * cos - sin * sin);
                            Self::new(
                                ((1.0 - t * t) / denominator).copysign(re),
                                4.0 * t * sin * cos / denominator,
                            )
                        } else {
                            // Sum of squares avoids cancellation near imaginary poles.
                            let sinh = re.sinh();
                            let denominator = sinh * sinh + cos * cos;
                            Self::new(sinh * re.cosh() / denominator, sin * cos / denominator)
                        }
                    }
                    Sigmoid => Self::ONE / (Self::ONE + (-self).evaluate(Exp)),
                    Sinc if self == Self::ZERO => Self::ONE,
                    Sinc => {
                        let angle = Self::from_f64(PI) * self;
                        angle.evaluate(Sin) / angle
                    }
                    Deg2rad | Rad2deg => unreachable!("angle conversion requires a real input"),
                }
            }
        }
    };
}

complex_math!(f32);
complex_math!(f64);

impl<T: NumericElement> CpuTensor<T> {
    pub(super) fn transcendental(&self, layout: Layout, op: Transcendental) -> Self
    where
        T::OpMath: TranscendentalMath,
    {
        self.unary_in_layout(
            layout,
            op.saved(),
            move |input| T::from_opmath(input.to_opmath().evaluate(op)),
            move |grad, saved| op.gradient(grad, saved),
        )
    }
}
