from typing import Literal, Optional, List
from pydantic import BaseModel, Field

TxType = Literal["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

class Transaction(BaseModel):
    type: TxType
    amount: float = Field(..., ge=0, le=1e30, allow_inf_nan=False, description="Transaction amount (PaySim contains valid 0-amount rows)")
    step: Optional[int] = Field(None, ge=0, description="PaySim starts at 1; hour_of_day = (step - 1) % 24 if hour not given")
    hour_of_day: Optional[int] = Field(None, ge=0, le=23)
    nameDest: Optional[str] = Field(None, max_length=128)
    dest_prior_tx_count: Optional[int] = Field(None, ge=0, le=2147483647, description="Transactions at earlier steps; pass explicitly for stateless replay")
    account_age: Optional[Literal[">1y", "180-365d", "30-180d", "<30d"]] = None
    device_status: Optional[Literal["known", "new", "suspicious"]] = None
    failed_attempts: Optional[Literal["0", "1", "2-3", "4+"]] = None
    addr_mismatch: Optional[Literal["match", "mismatch"]] = None
    ip_billing_dist: Optional[Literal["same_city", "same_country", "foreign_near", "foreign_far"]] = None

class Reason(BaseModel):
    feature: str; value: float; shap: float

class ScoreResponse(BaseModel):
    raw_prob: float; cal_prob: float
    action: Literal["APPROVE", "MANUAL_REVIEW", "AUTO_BLOCK"]
    defaults_used: List[str]
    top_reasons: Optional[List[Reason]] = None

class BatchRequest(BaseModel):
    transactions: List[Transaction] = Field(..., min_length=1, max_length=1000)
