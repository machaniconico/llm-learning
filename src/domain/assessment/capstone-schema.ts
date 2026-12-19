import { z } from "zod";
export const CAPSTONE_DIVERGENCE_LIMIT = 1.5;

// Interpret each Number as its shortest round-trip decimal, including 5e-324.
function decimal(value: number) {
  const [mantissa, exponent = "0"] = value.toString().split("e");
  const [whole, fraction = ""] = mantissa!.split(".");
  return {
    coefficient: BigInt(whole + fraction),
    power: Number(exponent) - fraction.length,
  };
}

// Count units of 2^-1074 so all positive finite doubles share one scale.
// Subnormals have no implicit leading bit and already use that scale.
function binaryUnits(value: number): bigint {
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, value);
  const bits = view.getBigUint64(0);
  const exponent = bits >> 52n;
  const leadingBit = 1n << 52n;
  const fraction = bits & (leadingBit - 1n);
  if (exponent === 0n) return fraction;
  return (leadingBit + fraction) << (exponent - 1n);
}

function displayRatio(hi: bigint, lo: bigint, difference: bigint): string {
  if (difference === 0n) return String(CAPSTONE_DIVERGENCE_LIMIT);

  // Keep very large quotients readable, even beyond the Number range.
  const whole = (hi / lo).toString();
  if (whole.length > 20) {
    const fraction = whole.slice(1, 17).replace(/0+$/, "");
    return (
      whole[0] + (fraction ? "." + fraction : "") + "e+" + (whole.length - 1)
    );
  }

  // Round only the label. Increase precision if the label would imply equality.
  for (const places of [10, 16]) {
    const digits = ((hi * 10n ** BigInt(places) + lo / 2n) / lo).toString();
    const label = digits.slice(0, -places) + "." + digits.slice(-places);
    if (Number(label) !== CAPSTONE_DIVERGENCE_LIMIT)
      return label.replace(/0+$/, "").replace(/\.$/, "");
  }

  // A decimal can be closer to 1.5 than either adjacent representable Number.
  // Use the nearest representable label on the side selected by the exact test.
  return difference > 0n ? "1.5000000000000002" : "1.4999999999999998";
}

export function capstoneDivergence(e: number, m: number) {
  if (!Number.isFinite(e) || !Number.isFinite(m) || e <= 0 || m <= 0)
    return { required: false, ratio: null };

  const high = Math.max(e, m);
  const low = Math.min(e, m);
  const larger = decimal(high);
  const smaller = decimal(low);
  const power = Math.min(larger.power, smaller.power);
  const hi = larger.coefficient * 10n ** BigInt(larger.power - power);
  const lo = smaller.coefficient * 10n ** BigInt(smaller.power - power);
  // Either representation may establish equality. Only decimals decide order.
  const difference =
    2n * binaryUnits(high) === 3n * binaryUnits(low) ? 0n : 2n * hi - 3n * lo;
  return { required: difference > 0n, ratio: displayRatio(hi, lo, difference) };
}

export function requiresTrimmedCause(e: number, m: number) {
  return capstoneDivergence(e, m).required;
}

const finite = z.number().finite(),
  text = z.string().refine((s) => s.trim().length > 0);
const amount = z.object({ value: finite.positive(), unit: text });
const report = z
  .object({
    lossCurve: z.array(z.object({ step: finite, loss: finite })).min(2),
    ablation: z
      .object({
        experimentId: text,
        predictionText: text,
        choice: text,
        predictedAt: finite,
        revealedAt: finite,
      })
      .refine((a) => a.predictedAt <= a.revealedAt, { path: ["revealedAt"] }),
    estimate: amount,
    measurement: amount,
    assumption: text,
    trimmedCause: z.string().optional(),
    defence: z
      .array(
        z.object({
          promptId: text,
          answer: text,
          ratings: z.array(z.object({ itemId: text, rating: finite })).min(1),
        }),
      )
      .length(5)
      .refine(
        (items) => new Set(items.map((i) => i.promptId)).size === items.length,
      ),
  })
  .superRefine((r, ctx) => {
    if (r.estimate.unit !== r.measurement.unit)
      ctx.addIssue({
        code: "custom",
        path: ["measurement", "unit"],
        message: "単位をそろえてください。",
      });
    if (
      requiresTrimmedCause(r.estimate.value, r.measurement.value) &&
      !r.trimmedCause?.trim()
    )
      ctx.addIssue({
        code: "custom",
        path: ["trimmedCause"],
        message: "差が生じた原因を記入してください。",
      });
  });
export type CapstoneReport = z.infer<typeof report>;
export interface CapstoneFieldError {
  path: string;
  message: string;
}
export type CapstoneValidation =
  | { ok: true; report: CapstoneReport }
  | { ok: false; errors: CapstoneFieldError[] };
export function validateCapstoneReport(input: unknown): CapstoneValidation {
  const result = report.safeParse(input);
  return result.success
    ? { ok: true, report: result.data }
    : {
        ok: false,
        errors: result.error.issues.map((i) => ({
          path: i.path.join(".") || "report",
          message: i.message,
        })),
      };
}
