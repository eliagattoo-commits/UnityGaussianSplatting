using UnityEngine;
using GaussianSplatting.Runtime;

/// <summary>
/// Represents a single physical-photograph memory in Mixed Reality.
/// Aligns the Gaussian Splat reconstruction to the tracked photograph pose
/// and triggers materialisation, distance-based forgetting, and spatial audio.
/// </summary>
public class PhotoMemoryAnchor : MonoBehaviour
{
    [Header("Photograph Identity")]
    [Tooltip("Must match the Reference Image name in your XRReferenceImageLibrary.")]
    [SerializeField] private string referenceImageName = "Photo_01";
    [SerializeField] private bool activateOnStart = false;

    [Header("Memory Components")]
    [SerializeField] private GaussianSplatRenderer splatRenderer;
    [SerializeField] private MemoryOpacityController opacityController;
    [SerializeField] private MemoryMaterialisationController materialisationController;
    [SerializeField] private MemoryAudioController audioController;

    [Header("Alignment")]
    [SerializeField] private Vector3 localPositionOffset = Vector3.zero;
    [SerializeField] private Vector3 localEulerOffset = Vector3.zero;

    public string ReferenceImageName => referenceImageName;
    public bool IsActive { get; private set; }

    private void Awake()
    {
        if (splatRenderer == null)
            splatRenderer = GetComponentInChildren<GaussianSplatRenderer>(true);

        if (opacityController == null)
            opacityController = GetComponentInChildren<MemoryOpacityController>(true);

        if (materialisationController == null)
            materialisationController = GetComponentInChildren<MemoryMaterialisationController>(true);

        if (audioController == null)
            audioController = GetComponentInChildren<MemoryAudioController>(true);
    }

    private void Start()
    {
        if (activateOnStart)
            ActivateAtPose(transform.position, transform.rotation);
        else
            SetMemoryActive(false);
    }

    /// <summary>
    /// Anchors and reveals this memory at the detected physical photograph pose.
    /// </summary>
    public void ActivateAtPose(Vector3 photoPosition, Quaternion photoRotation)
    {
        transform.SetPositionAndRotation(
            photoPosition + photoRotation * localPositionOffset,
            photoRotation * Quaternion.Euler(localEulerOffset)
        );

        if (!IsActive)
        {
            SetMemoryActive(true);
            opacityController?.RestoreMemory();
            materialisationController?.RestartMaterialisation();
        }
    }

    /// <summary>
    /// Updates the anchor pose while the physical photograph is still being tracked.
    /// </summary>
    public void UpdatePose(Vector3 photoPosition, Quaternion photoRotation)
    {
        transform.SetPositionAndRotation(
            photoPosition + photoRotation * localPositionOffset,
            photoRotation * Quaternion.Euler(localEulerOffset)
        );
    }

    /// <summary>
    /// Hides the memory when dismissed or replaced by another photograph.
    /// </summary>
    public void DeactivateMemory()
    {
        opacityController?.HideMemory();
        SetMemoryActive(false);
    }

    private void SetMemoryActive(bool active)
    {
        IsActive = active;

        if (splatRenderer != null)
        {
            if (splatRenderer.gameObject != gameObject)
                splatRenderer.gameObject.SetActive(active);
            else
                splatRenderer.enabled = active;
        }
    }
}
