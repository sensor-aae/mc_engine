"use client";

import { useState } from "react";
import {
  PricingRequest,
  ProductType,
  VolMode,
  BarrierDirection,
  BarrierKnockType,
} from "@/types/pricing";

interface PricingFormProps {
  onSubmit: (request: PricingRequest) => void;
  isLoading: boolean;
}

const PRODUCT_TYPES: { value: ProductType; label: string }[] = [
  { value: "EUROPEAN_CALL", label: "European Call" },
  { value: "EUROPEAN_PUT", label: "European Put" },
  { value: "AMERICAN_CALL", label: "American Call" },
  { value: "AMERICAN_PUT", label: "American Put" },
  { value: "ASIAN_CALL", label: "Asian Call (Arithmetic)" },
  { value: "ASIAN_PUT", label: "Asian Put (Arithmetic)" },
  { value: "BARRIER_CALL", label: "Barrier Call" },
  { value: "BARRIER_PUT", label: "Barrier Put" },
  { value: "DIGITAL_CALL", label: "Digital Call" },
  { value: "DIGITAL_PUT", label: "Digital Put" },
];

export default function PricingForm({ onSubmit, isLoading }: PricingFormProps) {
  const [productType, setProductType] = useState<ProductType>("EUROPEAN_CALL");
  const [S0, setS0] = useState(100);
  const [K, setK] = useState(100);
  const [T, setT] = useState(1.0);
  const [r, setR] = useState(0.05);
  const [q, setQ] = useState(0.0);
  const [sigma, setSigma] = useState(0.2);
  const [paths, setPaths] = useState(100000);
  const [steps, setSteps] = useState(252);
  const [antithetic, setAntithetic] = useState(true);
  const [controlVariate, setControlVariate] = useState(false);

  const [barrier, setBarrier] = useState(120);
  const [barrierDirection, setBarrierDirection] = useState<BarrierDirection>("UP");
  const [barrierKnockType, setBarrierKnockType] = useState<BarrierKnockType>("OUT");
  const [digitalPayout, setDigitalPayout] = useState(1.0);

  const isAmericanOption =
    productType === "AMERICAN_CALL" || productType === "AMERICAN_PUT";
  const isBarrierOption =
    productType === "BARRIER_CALL" || productType === "BARRIER_PUT";
  const isDigitalOption =
    productType === "DIGITAL_CALL" || productType === "DIGITAL_PUT";

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();

    const request: PricingRequest = {
      product: {
        type: productType,
        S0,
        K,
        T,
        ...(isBarrierOption && {
          barrier,
          barrier_direction: barrierDirection,
          barrier_knock_type: barrierKnockType,
        }),
        ...(isDigitalOption && {
          digital_payout: digitalPayout,
        }),
      },
      market: {
        r,
        q,
      },
      vol: {
        mode: "constant" as VolMode,
        params: { sigma },
      },
      mc: {
        paths,
        steps,
        variance_reduction: {
          antithetic,
          control_variate: !isAmericanOption && controlVariate,
        },
      },
    };

    onSubmit(request);
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="card">
        <h2 className="text-lg font-semibold mb-4">Product</h2>
        <div className="grid grid-cols-2 gap-4">
          <div className="col-span-2">
            <label className="label">Option Type</label>
            <select
              value={productType}
              onChange={(e) => setProductType(e.target.value as ProductType)}
              className="input-field"
            >
              {PRODUCT_TYPES.map((pt) => (
                <option key={pt.value} value={pt.value}>
                  {pt.label}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="label">Spot Price (S0)</label>
            <input
              type="number"
              value={S0}
              onChange={(e) => setS0(parseFloat(e.target.value))}
              step="0.01"
              min="0.01"
              className="input-field"
            />
          </div>
          <div>
            <label className="label">Strike (K)</label>
            <input
              type="number"
              value={K}
              onChange={(e) => setK(parseFloat(e.target.value))}
              step="0.01"
              min="0.01"
              className="input-field"
            />
          </div>
          <div>
            <label className="label">Time to Maturity (T, years)</label>
            <input
              type="number"
              value={T}
              onChange={(e) => setT(parseFloat(e.target.value))}
              step="0.01"
              min="0.01"
              max="30"
              className="input-field"
            />
          </div>
        </div>

        {isBarrierOption && (
          <div className="mt-4 pt-4 border-t border-gray-200">
            <h3 className="text-md font-medium mb-3">Barrier Settings</h3>
            <div className="grid grid-cols-3 gap-4">
              <div>
                <label className="label">Barrier Level</label>
                <input
                  type="number"
                  value={barrier}
                  onChange={(e) => setBarrier(parseFloat(e.target.value))}
                  step="0.01"
                  min="0.01"
                  className="input-field"
                />
              </div>
              <div>
                <label className="label">Direction</label>
                <select
                  value={barrierDirection}
                  onChange={(e) =>
                    setBarrierDirection(e.target.value as BarrierDirection)
                  }
                  className="input-field"
                >
                  <option value="UP">Up</option>
                  <option value="DOWN">Down</option>
                </select>
              </div>
              <div>
                <label className="label">Knock Type</label>
                <select
                  value={barrierKnockType}
                  onChange={(e) =>
                    setBarrierKnockType(e.target.value as BarrierKnockType)
                  }
                  className="input-field"
                >
                  <option value="OUT">Out</option>
                  <option value="IN">In</option>
                </select>
              </div>
            </div>
          </div>
        )}

        {isDigitalOption && (
          <div className="mt-4 pt-4 border-t border-gray-200">
            <h3 className="text-md font-medium mb-3">Digital Settings</h3>
            <div>
              <label className="label">Payout Amount</label>
              <input
                type="number"
                value={digitalPayout}
                onChange={(e) => setDigitalPayout(parseFloat(e.target.value))}
                step="0.01"
                min="0.01"
                className="input-field w-1/3"
              />
            </div>
          </div>
        )}
      </div>

      <div className="card">
        <h2 className="text-lg font-semibold mb-4">Market Parameters</h2>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="label">Risk-free Rate (r)</label>
            <input
              type="number"
              value={r}
              onChange={(e) => setR(parseFloat(e.target.value))}
              step="0.001"
              min="-0.1"
              max="0.5"
              className="input-field"
            />
          </div>
          <div>
            <label className="label">Dividend Yield (q)</label>
            <input
              type="number"
              value={q}
              onChange={(e) => setQ(parseFloat(e.target.value))}
              step="0.001"
              min="0"
              max="0.3"
              className="input-field"
            />
          </div>
        </div>
      </div>

      <div className="card">
        <h2 className="text-lg font-semibold mb-4">Volatility</h2>
        <div>
          <label className="label">Volatility (sigma)</label>
          <input
            type="number"
            value={sigma}
            onChange={(e) => setSigma(parseFloat(e.target.value))}
            step="0.01"
            min="0.01"
            max="5"
            className="input-field w-1/2"
          />
        </div>
      </div>

      <div className="card">
        <h2 className="text-lg font-semibold mb-4">Monte Carlo Settings</h2>
        <div className="grid grid-cols-2 gap-4">
          <div>
            <label className="label">Number of Paths</label>
            <input
              type="number"
              value={paths}
              onChange={(e) => setPaths(parseInt(e.target.value))}
              step="1"
              min="1000"
              max="1000000"
              className="input-field"
            />
          </div>
          <div>
            <label className="label">Time Steps</label>
            <input
              type="number"
              value={steps}
              onChange={(e) => setSteps(parseInt(e.target.value))}
              step="1"
              min={isAmericanOption ? 2 : 1}
              max="1000"
              className="input-field"
            />
          </div>
        </div>
        <div className="mt-4">
          <h3 className="text-md font-medium mb-2">Variance Reduction</h3>
          <div className="flex space-x-6">
            <label className="flex items-center space-x-2">
              <input
                type="checkbox"
                checked={antithetic}
                onChange={(e) => setAntithetic(e.target.checked)}
                className="h-4 w-4 text-primary-600 rounded"
              />
              <span className="text-sm">Antithetic Variates</span>
            </label>
            <label className="flex items-center space-x-2">
              <input
                type="checkbox"
                checked={!isAmericanOption && controlVariate}
                disabled={isAmericanOption}
                onChange={(e) => setControlVariate(e.target.checked)}
                className="h-4 w-4 text-primary-600 rounded"
              />
              <span className="text-sm">Control Variate (BS)</span>
            </label>
          </div>
        </div>
      </div>

      <button type="submit" disabled={isLoading} className="btn-primary w-full">
        {isLoading ? "Pricing..." : "Price Option"}
      </button>
    </form>
  );
}
