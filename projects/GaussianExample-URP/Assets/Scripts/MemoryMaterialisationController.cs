using UnityEngine;
using GaussianSplatting.Runtime;

public class MemoryMaterialisationController : MonoBehaviour
{
    [Header("Renderer")]
    [SerializeField] private GaussianSplatRenderer splat;
    [SerializeField] private MemoryOpacityController opacityController;

    [Header("Materialisation")]
    [SerializeField] private float duration = 8f;
    [SerializeField, Range(0f, 0.25f)] private float initialDensity = 0.003f;
    [SerializeField] private float clusterSize = 2.5f;

    [Header("Brightness")]
    [SerializeField] private float pulseIntensity = 0.12f;
    [SerializeField] private float pulseFrequency = 1.2f;

    [Header("Stabilisation")]
    [SerializeField, Range(0f, 1f)] private float stabilisationStart = 0.7f;

    [Header("Distance Dissolution")]
    [SerializeField] private bool dissolveWithDistance = true;
    [SerializeField] private float dissolveSmoothness = 3f;

    private float elapsed;
    private bool started;
    private float smoothedReveal;
    private float externalDissolveFactor = 1f;

    private void Awake()
    {
        if (splat == null)
            splat = GetComponent<GaussianSplatRenderer>();

        if (opacityController == null)
            opacityController = GetComponent<MemoryOpacityController>();

        if (splat == null)
        {
            Debug.LogError(
                "MemoryMaterialisationController: GaussianSplatRenderer not found.",
                this
            );
            enabled = false;
        }
    }

    private void Update()
    {
        if (!splat.HasValidRenderSetup)
            return;

        if (!started)
        {
            started = true;
            elapsed = 0f;
            smoothedReveal = 0f;
            externalDissolveFactor = 1f;
        }

        elapsed += Time.deltaTime;

        float progress = Mathf.Clamp01(elapsed / Mathf.Max(0.01f, duration));
        float targetReveal = Mathf.SmoothStep(0f, 1f, progress) * externalDissolveFactor;

        if (dissolveWithDistance && opacityController != null)
            targetReveal *= opacityController.DistanceFactor;

        smoothedReveal = Mathf.Lerp(
            smoothedReveal,
            targetReveal,
            1f - Mathf.Exp(-dissolveSmoothness * Time.deltaTime)
        );

        // Animation gradually settles near completion.
        float stabilisation = 1f - Mathf.SmoothStep(
            stabilisationStart,
            1f,
            smoothedReveal
        );

        splat.m_MemoryStartSplatScale = 1f;
        splat.m_MemoryRevealProgress = smoothedReveal;
        splat.m_MemoryInitialDensity = initialDensity;
        splat.m_MemoryTime = elapsed;
        splat.m_MemoryOriginLocal = Vector3.zero;
        splat.m_MemoryWaveParams = Vector4.zero;

        splat.m_MemoryParams = new Vector4(
            clusterSize,
            0f,
            pulseIntensity * stabilisation,
            pulseFrequency
        );
    }

    public void SetExternalDissolveFactor(float factor)
    {
        externalDissolveFactor = Mathf.Clamp01(factor);
    }

    public void RestartMaterialisation()
    {
        elapsed = 0f;
        started = false;
        smoothedReveal = 0f;
        externalDissolveFactor = 1f;

        if (splat != null)
        {
            splat.m_MemoryRevealProgress = 0f;
            splat.m_MemoryTime = 0f;
        }
    }
}
