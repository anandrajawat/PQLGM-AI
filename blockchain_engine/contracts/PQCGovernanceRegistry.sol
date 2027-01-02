// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title PQCGovernanceRegistry
 * @notice Experimental reference contract for PQLGM-AI cryptographic agility governance.
 * @dev Enforces policy-epoch parity with `blockchain_engine/pqc_chain.py` (PQCPolicyEngine):
 *        - LegacyClassical: accepts all approved algorithms (warns only if deprecated).
 *        - HybridTransition: rejects deprecated algorithms (e.g., RSA-2048 or past
 *          deprecationEpoch); accepts PQC/Hybrid; accepts non-deprecated classical
 *          ECC/Ed25519 with a transition warning.
 *        - PQCOnly: accepts ONLY approved, non-deprecated post-quantum or hybrid schemes.
 *
 * HASHING DISTINCTION (resolving PQLGM B15):
 *   Ethereum's native `keccak256` opcode is NOT NIST FIPS 202 `SHA3-256` (different
 *   domain-separation padding bytes: 0x01 vs 0x06). This contract uses `keccak256` solely
 *   for internal algorithm-key mapping and stores off-chain NIST SHA3-256 report
 *   commitments as opaque `bytes32` values — it does NOT claim to recompute SHA3-256 on-chain.
 *
 * SCIENTIFIC INTEGRITY NOTICE:
 *   This is an unaudited reference contract for research simulation. On-chain policy
 *   registration does NOT make an Ethereum-compatible chain quantum-safe.
 */
contract PQCGovernanceRegistry {
    enum EpochMode {
        LegacyClassical,
        HybridTransition,
        PQCOnly
    }

    enum PolicyDecision {
        RejectedUnapproved,
        RejectedDeprecated,
        RejectedClassicalNotPQC,
        AllowedTransitionWarning,
        AllowedLegacy,
        AllowedQuantumResilient,
        AllowedPQCEnforced
    }

    struct AlgorithmPolicy {
        string name;
        bool isPostQuantum;
        bool isHybrid;
        bool isApproved;
        uint8 nistSecurityLevel;
        uint64 activationEpoch;
        uint64 deprecationEpoch; // 0 = no scheduled deprecation
        uint256 version;
        bytes32 standardDocHash; // Off-chain FIPS/NIST document digest
    }

    struct AuditAnchor {
        bytes32 reportCommitmentSha3_256; // Opaque off-chain NIST SHA3-256 commitment
        string jurisdiction;
        string frameworkVersion;
        uint64 timestamp;
        address submittedBy;
    }

    address public governanceAdmin;
    EpochMode public currentEpochMode;
    mapping(bytes32 => AlgorithmPolicy) public policies;
    AuditAnchor[] public auditAnchors;

    event PolicyUpdated(
        bytes32 indexed algId,
        string name,
        bool isPQC,
        bool isHybrid,
        bool isApproved,
        uint8 nistLevel,
        uint64 activationEpoch,
        uint64 deprecationEpoch,
        uint256 version
    );
    event EpochModeChanged(EpochMode previousMode, EpochMode newMode);
    event AuditReportAnchored(uint256 indexed anchorId, bytes32 commitmentSha3_256, string jurisdiction, string frameworkVersion);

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
        bool isHybrid,
        bool isApproved,
        uint8 nistSecurityLevel,
        uint64 activationEpoch,
        uint64 deprecationEpoch,
        bytes32 standardDocHash
    ) external onlyAdmin {
        bytes32 algId = keccak256(bytes(name));
        uint256 nextVersion = policies[algId].version + 1;
        policies[algId] = AlgorithmPolicy({
            name: name,
            isPostQuantum: isPostQuantum,
            isHybrid: isHybrid,
            isApproved: isApproved,
            nistSecurityLevel: nistSecurityLevel,
            activationEpoch: activationEpoch,
            deprecationEpoch: deprecationEpoch,
            version: nextVersion,
            standardDocHash: standardDocHash
        });
        emit PolicyUpdated(algId, name, isPostQuantum, isHybrid, isApproved, nistSecurityLevel, activationEpoch, deprecationEpoch, nextVersion);
    }

    function revokeAlgorithm(string calldata name) external onlyAdmin {
        bytes32 algId = keccak256(bytes(name));
        policies[algId].isApproved = false;
        policies[algId].version += 1;
        AlgorithmPolicy memory p = policies[algId];
        emit PolicyUpdated(algId, name, p.isPostQuantum, p.isHybrid, false, p.nistSecurityLevel, p.activationEpoch, p.deprecationEpoch, p.version);
    }

    function setEpochMode(EpochMode newMode) external onlyAdmin {
        EpochMode prev = currentEpochMode;
        currentEpochMode = newMode;
        emit EpochModeChanged(prev, newMode);
    }

    function anchorGovernanceReport(
        bytes32 reportCommitmentSha3_256,
        string calldata jurisdiction,
        string calldata frameworkVersion
    ) external onlyAdmin {
        uint256 id = auditAnchors.length;
        auditAnchors.push(AuditAnchor({
            reportCommitmentSha3_256: reportCommitmentSha3_256,
            jurisdiction: jurisdiction,
            frameworkVersion: frameworkVersion,
            timestamp: uint64(block.timestamp),
            submittedBy: msg.sender
        }));
        emit AuditReportAnchored(id, reportCommitmentSha3_256, jurisdiction, frameworkVersion);
    }

    /**
     * @notice Evaluates transaction signature algorithm policy identically to Python PQCPolicyEngine.
     */
    function evaluateAlgorithmPolicy(string calldata name, uint64 currentEpoch)
        public
        view
        returns (bool allowed, PolicyDecision decision)
    {
        AlgorithmPolicy memory p = policies[keccak256(bytes(name))];
        if (!p.isApproved || (p.activationEpoch > 0 && currentEpoch < p.activationEpoch)) {
            return (false, PolicyDecision.RejectedUnapproved);
        }

        bool isDeprecated = (p.deprecationEpoch > 0 && currentEpoch >= p.deprecationEpoch);

        if (currentEpochMode == EpochMode.LegacyClassical) {
            return (true, PolicyDecision.AllowedLegacy);
        }

        if (currentEpochMode == EpochMode.HybridTransition) {
            if (isDeprecated) {
                return (false, PolicyDecision.RejectedDeprecated);
            }
            if (p.isPostQuantum || p.isHybrid) {
                return (true, PolicyDecision.AllowedQuantumResilient);
            }
            return (true, PolicyDecision.AllowedTransitionWarning);
        }

        // EpochMode.PQCOnly
        if (isDeprecated) {
            return (false, PolicyDecision.RejectedDeprecated);
        }
        if (p.isPostQuantum || p.isHybrid) {
            return (true, PolicyDecision.AllowedPQCEnforced);
        }
        return (false, PolicyDecision.RejectedClassicalNotPQC);
    }

    function isAlgorithmCompliant(string calldata name) external view returns (bool) {
        (bool allowed, ) = evaluateAlgorithmPolicy(name, uint64(block.timestamp));
        return allowed;
    }

    function totalAuditAnchors() external view returns (uint256) {
        return auditAnchors.length;
    }
}
