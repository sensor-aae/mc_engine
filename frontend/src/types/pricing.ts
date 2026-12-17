export type ProductType =
  | "EUROPEAN_CALL"
  | "EUROPEAN_PUT"
  | "AMERICAN_CALL"
  | "AMERICAN_PUT"
  | "ASIAN_CALL"
  | "ASIAN_PUT"
  | "BARRIER_CALL"
  | "BARRIER_PUT"
  | "DIGITAL_CALL"
  | "DIGITAL_PUT";

export type BarrierDirection = "UP" | "DOWN";
export type BarrierKnockType = "IN" | "OUT";
export type VolMode = "constant" | "term_structure";

export interface ProductConfig {
  type: ProductType;
  S0: number;
  K: number;
  T: number;
  barrier?: number;
  barrier_direction?: BarrierDirection;
  barrier_knock_type?: BarrierKnockType;
  digital_payout?: number;
}

export interface MarketConfig {
  r: number;
  q: number;
}

export interface VolConfig {
  mode: VolMode;
  params: {
    sigma?: number;
    times?: number[];
    sigmas?: number[];
  };
}

export interface VarianceReductionSettings {
  antithetic: boolean;
  control_variate: boolean;
}

export interface MCConfig {
  paths: number;
  steps: number;
  variance_reduction: VarianceReductionSettings;
  seed?: number;
}

export interface PricingRequest {
  product: ProductConfig;
  market: MarketConfig;
  vol: VolConfig;
  mc: MCConfig;
}

export interface GreeksResponse {
  delta: number | null;
  gamma: number | null;
  vega: number | null;
}

export interface PricingResponse {
  price: number;
  stderr: number;
  ci95: [number, number];
  greeks: GreeksResponse | null;
  runtime_ms: number;
  n_paths: number;
}

export interface ProductTypeOption {
  value: ProductType;
  label: string;
}
