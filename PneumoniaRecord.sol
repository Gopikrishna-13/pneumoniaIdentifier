// SPDX-License-Identifier: MIT
pragma solidity ^0.8.0;

contract PneumoniaRecord {

    struct Prediction {
        string  patientId;
        string  imageHash;
        string  finalResult;       // "NORMAL" or "PNEUMONIA"
        uint256 confidence;        // e.g. 9312 means 93.12%
        string  modelVotes;        // JSON string of individual model votes
        uint256 timestamp;
        address recordedBy;        // wallet address that submitted
    }

    // All records stored here
    Prediction[] public predictions;

    // Event emitted on every new record
    event PredictionStored(
        uint256 indexed recordId,
        string  patientId,
        string  finalResult,
        uint256 confidence,
        uint256 timestamp
    );

    // Store a new prediction
    function storePrediction(
        string memory _patientId,
        string memory _imageHash,
        string memory _finalResult,
        uint256       _confidence,
        string memory _modelVotes
    ) public returns (uint256) {
        Prediction memory p = Prediction({
            patientId  : _patientId,
            imageHash  : _imageHash,
            finalResult: _finalResult,
            confidence : _confidence,
            modelVotes : _modelVotes,
            timestamp  : block.timestamp,
            recordedBy : msg.sender
        });

        predictions.push(p);
        uint256 recordId = predictions.length - 1;

        emit PredictionStored(recordId, _patientId, _finalResult, _confidence, block.timestamp);
        return recordId;
    }

    // Retrieve a single prediction by ID
    function getPrediction(uint256 _id) public view returns (
        string memory patientId,
        string memory imageHash,
        string memory finalResult,
        uint256       confidence,
        string memory modelVotes,
        uint256       timestamp,
        address       recordedBy
    ) {
        require(_id < predictions.length, "Record does not exist");
        Prediction memory p = predictions[_id];
        return (
            p.patientId,
            p.imageHash,
            p.finalResult,
            p.confidence,
            p.modelVotes,
            p.timestamp,
            p.recordedBy
        );
    }

    // Total number of records stored
    function getTotalRecords() public view returns (uint256) {
        return predictions.length;
    }
}
