// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title PQCGovernanceRegistry
 * @notice Experimental reference contract for PQLGM-AI cryptographic agility governance.
 * @dev Records approved algorithm policies, deprecation epochs, key-rotation commitments,
 *      and SHA3-256 governance audit hashes on an Ethereum-compatible network.
 *
 * SCIENTIFIC INTEGRITY NOTICE:
 * On-chain policy registration does NOT make an Ethereum-compatible chain quantum-safe.
 * Current EVM L1 consensus and account signatures rely on ECDSA/BLS unless migrated via
 * protocol-level upgrades and audited PQC precompiles.
 */
contract PQCGovernanceRegistry {
    enum EpochMode {
        LegacyClassical,
        HybridTransition,
        PQCOnly
    }

    struct AlgorithmPolicy {
        string name;
        bool isPostQuantum;
        bool isApproved;
        uint8 nistSecurityLevel;
        uint64 deprecationEpoch;
        bytes32 standardDocHash;
    }

    struct AuditAnchor {
        bytes32 reportCommitment; // SHA3-256 hash of off-chain PQLGM-AI report
        string jurisdiction;
        uint64 timestamp;
        address submittedBy;
    }

    address public governanceAdmin;
    EpochMode public currentEpochMode;
    mapping(bytes32 => AlgorithmPolicy) public policies;
    AuditAnchor[] public auditAnchors;

    event PolicyUpdated(bytes32 indexed algId, string name, bool isPQC, bool isApproved, uint8 nistLevel);
    event EpochModeChanged(EpochMode previousMode, EpochMode newMode);
    event AuditReportAnchored(uint256 indexed anchorId, bytes32 commitment, string jurisdiction);

    modifier onlyAdmin() {
        require(msg.sender == governanceAdmin, "PQLGM: caller is not governance admin");
        _;
    }

    constructor() {
        governanceAdmin = msg.sender;
        currentEpochMode = EpochMode.HybridTransition;
    }

    function setAlgorithmPolicy(
        string calldata name,
        bool isPostQuantum,
        bool isApproved,
        uint8 nistSecurityLevel,
        uint64 deprecationEpoch,
        bytes32 standardDocHash
    ) external onlyAdmin {
        bytes32 algId = keccak256(bytes(name));
        policies[algId] = AlgorithmPolicy({
            name: name,
            isPostQuantum: isPostQuantum,
            isApproved: isApproved,
            nistSecurityLevel: nistSecurityLevel,
            deprecationEpoch: deprecationEpoch,
            standardDocHash: standardDocHash
        });
        emit PolicyUpdated(algId, name, isPostQuantum, isApproved, nistSecurityLevel);
    }

    function setEpochMode(EpochMode newMode) external onlyAdmin {
        EpochMode prev = currentEpochMode;
        currentEpochMode = newMode;
        emit EpochModeChanged(prev, newMode);
    }

    function anchorGovernanceReport(bytes32 reportCommitment, string calldata jurisdiction) external onlyAdmin {
        uint256 id = auditAnchors.length;
        auditAnchors.push(AuditAnchor({
            reportCommitment: reportCommitment,
            jurisdiction: jurisdiction,
            timestamp: uint64(block.timestamp),
            submittedBy: msg.sender
        }));
        emit AuditReportAnchored(id, reportCommitment, jurisdiction);
    }

    function isAlgorithmCompliant(string calldata name) external view returns (bool) {
        AlgorithmPolicy memory p = policies[keccak256(bytes(name))];
        if (!p.isApproved) return false;
        if (currentEpochMode == EpochMode.PQCOnly) return p.isPostQuantum;
        return true;
    }

    function totalAuditAnchors() external view returns (uint256) {
        return auditAnchors.length;
    }
}
