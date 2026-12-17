"use client";

import { PricingResponse } from "@/types/pricing";

interface ResultsPanelProps {
  result: PricingResponse | null;
  error: string | null;
}

export default function ResultsPanel({ result, error }: ResultsPanelProps) {
  if (error) {
    return (
      <div className="card bg-red-50 border border-red-200">
        <h2 className="text-lg font-semibold text-red-700 mb-2">Error</h2>
        <p className="text-red-600">{error}</p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="card bg-gray-50">
        <div className="text-center text-gray-500 py-8">
          <p>Configure your option and click "Price Option" to see results</p>
        </div>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="card">
        <h2 className="text-lg font-semibold mb-4">Pricing Results</h2>

        <div className="grid grid-cols-2 gap-6">
          <div>
            <div className="text-sm text-gray-500">Option Price</div>
            <div className="text-3xl font-bold text-primary-600">
              ${result.price.toFixed(4)}
            </div>
          </div>

          <div>
            <div className="text-sm text-gray-500">Standard Error</div>
            <div className="text-xl font-semibold text-gray-700">
              {result.stderr.toFixed(6)}
            </div>
          </div>

          <div className="col-span-2">
            <div className="text-sm text-gray-500">95% Confidence Interval</div>
            <div className="text-lg font-medium text-gray-700">
              [${result.ci95[0].toFixed(4)}, ${result.ci95[1].toFixed(4)}]
            </div>
            <div className="mt-2 h-2 bg-gray-200 rounded-full relative">
              <div
                className="absolute h-full bg-primary-400 rounded-full"
                style={{
                  left: `${Math.max(0, ((result.ci95[0] - result.ci95[0]) / (result.ci95[1] - result.ci95[0] || 1)) * 100)}%`,
                  right: `${Math.max(0, 100 - ((result.ci95[1] - result.ci95[0]) / (result.ci95[1] - result.ci95[0] || 1)) * 100)}%`,
                }}
              />
              <div
                className="absolute w-1 h-4 bg-primary-600 rounded -top-1"
                style={{
                  left: `${((result.price - result.ci95[0]) / (result.ci95[1] - result.ci95[0] || 1)) * 100}%`,
                }}
              />
            </div>
          </div>
        </div>
      </div>

      {result.greeks && (
        <div className="card">
          <h2 className="text-lg font-semibold mb-4">Estimated Greeks</h2>
          <div className="grid grid-cols-3 gap-4">
            <div>
              <div className="text-sm text-gray-500">Delta (Δ)</div>
              <div className="text-xl font-semibold">
                {result.greeks.delta !== null
                  ? result.greeks.delta.toFixed(4)
                  : "N/A"}
              </div>
            </div>
            <div>
              <div className="text-sm text-gray-500">Gamma (Γ)</div>
              <div className="text-xl font-semibold">
                {result.greeks.gamma !== null
                  ? result.greeks.gamma.toFixed(6)
                  : "N/A"}
              </div>
            </div>
            <div>
              <div className="text-sm text-gray-500">Vega (ν)</div>
              <div className="text-xl font-semibold">
                {result.greeks.vega !== null
                  ? (result.greeks.vega / 100).toFixed(4)
                  : "N/A"}
              </div>
              <div className="text-xs text-gray-500">Per 1 volatility percentage point</div>
            </div>
          </div>
        </div>
      )}

      <div className="card bg-gray-50">
        <h2 className="text-lg font-semibold mb-4">Simulation Details</h2>
        <div className="grid grid-cols-2 gap-4 text-sm">
          <div>
            <span className="text-gray-500">Paths Used:</span>{" "}
            <span className="font-medium">
              {result.n_paths.toLocaleString()}
            </span>
          </div>
          <div>
            <span className="text-gray-500">Runtime:</span>{" "}
            <span className="font-medium">{result.runtime_ms.toFixed(1)} ms</span>
          </div>
        </div>
      </div>
    </div>
  );
}
