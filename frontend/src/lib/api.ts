import { PricingRequest, PricingResponse } from "@/types/pricing";

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export async function priceOption(request: PricingRequest): Promise<PricingResponse> {
  const response = await fetch(`${API_URL}/v1/price`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(request),
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Failed to price option");
  }

  return response.json();
}

export async function getProductTypes() {
  const response = await fetch(`${API_URL}/v1/product-types`);

  if (!response.ok) {
    throw new Error("Failed to fetch product types");
  }

  return response.json();
}

export async function healthCheck(): Promise<boolean> {
  try {
    const response = await fetch(`${API_URL}/health`);
    return response.ok;
  } catch {
    return false;
  }
}
