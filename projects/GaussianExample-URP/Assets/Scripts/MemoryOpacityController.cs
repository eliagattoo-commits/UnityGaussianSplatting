
using UnityEngine;
using GaussianSplatting.Runtime;

public class MemoryOpacityController : MonoBehaviour
{
    [Header("Gaussian Splat")]
    [SerializeField] private GaussianSplatRenderer splat;

    [Header("Memory Origin")]
    [SerializeField] private Transform memoryOrigin;
    [SerializeField] private Transform viewer;

    [Header("Initial Reconstruction")]
    [SerializeField] private bool revealOnStart = true;
    [SerializeField] private float revealDuration = 8f;

    [Header("Distance Based Forgetting")]
    [SerializeField] private bool useDistanceFade = true;
    [SerializeField] private float fadeStartDistance = 2f;
    [SerializeField] private float fadeEndDistance = 5f;

    [Header("Animation")]
    [SerializeField] private float fadeSmoothness = 2f;
    [SerializeField] private AnimationCurve revealCurve = AnimationCurve.EaseInOut(0f, 0f, 1f, 1f);

    private float originalOpacity;
    private float revealProgress;
    private float currentOpacity;
    private bool isRevealing;

    public float RevealProgress => revealProgress;
    public float DistanceFactor { get; private set; } = 1f;
    public float EffectiveVisibility => revealCurve.Evaluate(revealProgress) * DistanceFactor;
    public float CurrentOpacity => currentOpacity;

    private void Awake()
    {
        if (splat == null)
            splat = GetComponent<GaussianSplatRenderer>();

        if (splat == null)
        {
            Debug.LogError(
                "MemoryOpacityController: GaussianSplatRenderer missing!",
                this
            );
            enabled = false;
            return;
        }

        originalOpacity = splat.m_OpacityScale;
        currentOpacity = 0f;
        splat.m_OpacityScale = 0f;

        if (memoryOrigin == null)
            memoryOrigin = transform;
    }

    private void Start()
    {
        if (viewer == null && Camera.main != null)
            viewer = Camera.main.transform;

        if (revealOnStart)
            StartReveal();
        else
            revealProgress = 1f;
    }

    private void Update()
    {
        UpdateReveal();

        if (viewer == null && Camera.main != null)
            viewer = Camera.main.transform;

        float distanceFactor = 1f;

        if (useDistanceFade && viewer != null && memoryOrigin != null)
        {
            float distance = Vector3.Distance(
                viewer.position,
                memoryOrigin.position
            );

            distanceFactor = 1f - Mathf.SmoothStep(
                0f,
                1f,
                Mathf.InverseLerp(
                    fadeStartDistance,
                    fadeEndDistance,
                    distance
                )
            );
        }

        DistanceFactor = distanceFactor;

        float curvedReveal = revealCurve.Evaluate(revealProgress);
        float targetOpacity =
            originalOpacity * curvedReveal * distanceFactor;

        currentOpacity = Mathf.Lerp(
            currentOpacity,
            targetOpacity,
            Time.deltaTime * fadeSmoothness
        );

        splat.m_OpacityScale = currentOpacity;
    }

    private void UpdateReveal()
    {
        if (!isRevealing)
            return;

        revealProgress += Time.deltaTime / Mathf.Max(0.01f, revealDuration);

        revealProgress = Mathf.Clamp01(revealProgress);

        if (revealProgress >= 1f)
            isRevealing = false;
    }

    public void StartReveal()
    {
        revealProgress = 0f;
        isRevealing = true;
    }

    public void SetRevealProgress(float value)
    {
        revealProgress = Mathf.Clamp01(value);
        isRevealing = false;
    }

    public void HideMemory()
    {
        revealProgress = 0f;
        isRevealing = false;
    }

    public void RestoreMemory()
    {
        StartReveal();
    }
}
