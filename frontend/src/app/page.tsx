"use client";

import { useState } from "react";
import PricingForm from "@/components/PricingForm";
import ResultsPanel from "@/components/ResultsPanel";
import { PricingRequest, PricingResponse } from "@/types/pricing";
import { priceOption } from "@/lib/api";

export default function Home() {
  const [result, setResult] = useState<PricingResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handleSubmit = async (request: PricingRequest) => {
    setIsLoading(true);
    setError(null);

    try {
      const response = await priceOption(request);
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "An error occurred");
      setResult(null);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
      <div>
        <h2 className="text-2xl font-bold mb-6">Option Pricer</h2>
        <PricingForm onSubmit={handleSubmit} isLoading={isLoading} />
      </div>
      <div>
        <h2 className="text-2xl font-bold mb-6">Results</h2>
        <ResultsPanel result={result} error={error} />
      </div>
    </div>
  );
}
