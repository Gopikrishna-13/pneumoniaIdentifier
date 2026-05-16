"""
blockchain.py
Connects to a local Ganache blockchain via Web3.py.
If Ganache is not running, saves the prediction locally (pending_records.json)
and syncs when connection is restored.
"""

import os
import json
import hashlib
import time
from datetime import datetime

try:
    from web3 import Web3
    WEB3_AVAILABLE = True
except ImportError:
    WEB3_AVAILABLE = False

# ── Config ────────────────────────────────────────────────────────────
GANACHE_URL      = "http://127.0.0.1:7545"   # default Ganache port
PENDING_FILE     = "../model/pending_records.json"
TX_LOG_FILE      = "../model/tx_log.json"
CONTRACT_FILE    = "../model/contract_address.txt"
CONTRACT_ABI_FILE= "../model/contract_abi.json"


# ── Helpers ───────────────────────────────────────────────────────────
def hash_image(pil_image):
    """SHA-256 hash of raw image bytes — unique fingerprint of the X-ray."""
    import io
    buf = io.BytesIO()
    pil_image.save(buf, format="PNG")
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _load_pending():
    if os.path.exists(PENDING_FILE):
        with open(PENDING_FILE) as f:
            return json.load(f)
    return []


def _save_pending(records):
    os.makedirs(os.path.dirname(PENDING_FILE), exist_ok=True)
    with open(PENDING_FILE, "w") as f:
        json.dump(records, f, indent=2)


def _append_tx_log(entry):
    os.makedirs(os.path.dirname(TX_LOG_FILE), exist_ok=True)
    log = []
    if os.path.exists(TX_LOG_FILE):
        with open(TX_LOG_FILE) as f:
            log = json.load(f)
    log.append(entry)
    with open(TX_LOG_FILE, "w") as f:
        json.dump(log, f, indent=2)


# ── Main class ────────────────────────────────────────────────────────
class PneumoniaBlockchain:

    def __init__(self):
        self.w3        = None
        self.contract  = None
        self.account   = None
        self.connected = False
        self._connect()

    def _connect(self):
        if not WEB3_AVAILABLE:
            print(" web3 not installed. Running in offline mode.")
            return

        try:
            self.w3 = Web3(Web3.HTTPProvider(GANACHE_URL, request_kwargs={"timeout": 3}))
            if self.w3.is_connected():
                self.account   = self.w3.eth.accounts[0]
                self.contract  = self._load_contract()
                self.connected = True
                print(f"Connected to Ganache  |  Account: {self.account}")
            else:
                print("Ganache not reachable. Offline mode active.")
        except Exception as e:
            print(f"Blockchain connection failed: {e}. Offline mode active.")

    def _load_contract(self):
        """Load deployed contract ABI + address."""
        if not (os.path.exists(CONTRACT_FILE) and os.path.exists(CONTRACT_ABI_FILE)):
            print("Contract not deployed yet. "
                  "Deploy PneumoniaRecord.sol via Remix and save address/ABI.")
            return None
        with open(CONTRACT_FILE)     as f: address = f.read().strip()
        with open(CONTRACT_ABI_FILE) as f: abi     = json.load(f)
        return self.w3.eth.contract(
            address=Web3.to_checksum_address(address),
            abi=abi
        )

    # ── Public API ────────────────────────────────────────────────────
    def store_prediction(self, patient_id, image_hash,
                         final_result, confidence, model_votes):
        """
        Store a prediction on-chain.
        Falls back to local file if Ganache is unreachable.

        Args:
            patient_id   : str
            image_hash   : str  (SHA-256 of the X-ray)
            final_result : str  "NORMAL" or "PNEUMONIA"
            confidence   : float  (0-100)
            model_votes  : dict  {model: {label, confidence}}

        Returns:
            dict with status, tx_hash or record_id, and timestamp
        """
        record = {
            "patient_id"  : patient_id,
            "image_hash"  : image_hash,
            "final_result": final_result,
            "confidence"  : confidence,
            "model_votes" : model_votes,
            "timestamp"   : datetime.utcnow().isoformat(),
        }

        # ── Online path ──────────────────────────────────────────────
        if self.connected and self.contract:
            try:
                votes_json   = json.dumps(model_votes)
                conf_int     = int(confidence * 100)   # e.g. 93.12 → 9312

                tx_hash = self.contract.functions.storePrediction(
                    patient_id,
                    image_hash,
                    final_result,
                    conf_int,
                    votes_json,
                ).transact({"from": self.account, "gas": 300000})

                receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
                tx_str  = tx_hash.hex()

                entry = {**record, "tx_hash": tx_str,
                         "block": receipt.blockNumber, "status": "on-chain"}
                _append_tx_log(entry)

                return {
                    "status"   : "on-chain",
                    "tx_hash"  : tx_str,
                    "block"    : receipt.blockNumber,
                    "timestamp": record["timestamp"],
                }

            except Exception as e:
                print(f" On-chain write failed: {e}. Saving locally.")

        # ── Offline path ─────────────────────────────────────────────
        pending = _load_pending()
        record["status"]    = "pending"
        record["record_id"] = len(pending)
        pending.append(record)
        _save_pending(pending)
        _append_tx_log(record)

        return {
            "status"   : "saved-locally",
            "record_id": record["record_id"],
            "timestamp": record["timestamp"],
            "message"  : "Will sync to blockchain when Ganache is available.",
        }

    def sync_pending(self):
        """Push all locally-saved records to the blockchain."""
        if not (self.connected and self.contract):
            print("  Cannot sync — not connected to Ganache.")
            return 0

        pending = _load_pending()
        if not pending:
            print("  No pending records to sync.")
            return 0

        synced = 0
        still_pending = []

        for rec in pending:
            try:
                votes_json = json.dumps(rec["model_votes"])
                conf_int   = int(rec["confidence"] * 100)

                tx_hash = self.contract.functions.storePrediction(
                    rec["patient_id"],
                    rec["image_hash"],
                    rec["final_result"],
                    conf_int,
                    votes_json,
                ).transact({"from": self.account, "gas": 300000})

                receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash)
                rec["tx_hash"] = tx_hash.hex()
                rec["block"]   = receipt.blockNumber
                rec["status"]  = "on-chain"
                _append_tx_log(rec)
                synced += 1
                print(f"    Synced record {rec.get('record_id')} → tx {tx_hash.hex()[:16]}...")

            except Exception as e:
                print(f"   Failed to sync record {rec.get('record_id')}: {e}")
                still_pending.append(rec)

        _save_pending(still_pending)
        print(f"\n🔗  Synced {synced} records. {len(still_pending)} still pending.")
        return synced

    def get_total_records(self):
        if self.connected and self.contract:
            return self.contract.functions.getTotalRecords().call()
        

    def get_record(self, record_id):
        if self.connected and self.contract:
            return self.contract.functions.getPrediction(record_id).call()
        
