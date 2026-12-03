using UnityEngine;

/// <summary>
/// Allows the user to point/gaze at a physical photograph marker (with a Collider)
/// in Mixed Reality to activate its corresponding PhotoMemoryAnchor.
/// Works both on Meta Quest and in the XR Interaction Simulator.
/// </summary>
public class PhotoMemoryGazeSelector : MonoBehaviour
{
    [Header("Ray Source")]
    [Tooltip("Defaults to Camera.main if left empty. Assign a controller ray origin for hand/controller pointing.")]
    [SerializeField] private Transform rayOrigin;
    [SerializeField] private float maxDistance = 5f;
    [SerializeField] private LayerMask photoLayerMask = ~0;

    [Header("Dwell Activation")]
    [SerializeField] private float dwellDuration = 0.75f;
    [SerializeField] private bool deactivatePreviousMemory = true;

    private PhotoMemoryAnchor hoveredAnchor;
    private PhotoMemoryAnchor activeAnchor;
    private float dwellTimer;

    private void Start()
    {
        if (rayOrigin == null && Camera.main != null)
            rayOrigin = Camera.main.transform;
    }

    private void Update()
    {
        if (rayOrigin == null)
        {
            if (Camera.main != null)
                rayOrigin = Camera.main.transform;
            else
                return;
        }

        Ray ray = new Ray(rayOrigin.position, rayOrigin.forward);
        if (Physics.Raycast(ray, out RaycastHit hit, maxDistance, photoLayerMask))
        {
            PhotoMemoryAnchor anchor = hit.collider.GetComponentInParent<PhotoMemoryAnchor>();
            if (anchor != null)
            {
                if (anchor != hoveredAnchor)
                {
                    hoveredAnchor = anchor;
                    dwellTimer = 0f;
                }

                if (anchor != activeAnchor)
                {
                    dwellTimer += Time.deltaTime;
                    if (dwellTimer >= dwellDuration)
                        SelectMemory(anchor);
                }

                return;
            }
        }

        hoveredAnchor = null;
        dwellTimer = 0f;
    }

    public void SelectMemory(PhotoMemoryAnchor anchor)
    {
        if (anchor == null)
            return;

        if (deactivatePreviousMemory && activeAnchor != null && activeAnchor != anchor)
            activeAnchor.DeactivateMemory();

        activeAnchor = anchor;
        activeAnchor.ActivateAtPose(anchor.transform.position, anchor.transform.rotation);
    }
}
