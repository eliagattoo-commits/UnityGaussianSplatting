using UnityEngine;

/// <summary>
/// Synchronises spatial ambient sound / AI-generated music with the memory's
/// materialisation and distance-based forgetting state.
/// </summary>
[DisallowMultipleComponent]
public class MemoryAudioController : MonoBehaviour
{
    [Header("References")]
    [SerializeField] private MemoryOpacityController opacityController;
    [SerializeField] private AudioSource[] audioSources;
    [SerializeField] private AudioLowPassFilter lowPassFilter;

    [Header("Volume")]
    [SerializeField, Range(0f, 1f)] private float maxVolume = 0.85f;
    [SerializeField] private float fadeSpeed = 3f;

    [Header("Dreamy Distance Filter")]
    [SerializeField] private bool modulateLowPass = true;
    [SerializeField] private float minCutoffFrequency = 500f;
    [SerializeField] private float maxCutoffFrequency = 22000f;

    private float currentWeight;

    private void Awake()
    {
        if (opacityController == null)
            opacityController = GetComponent<MemoryOpacityController>();

        if (audioSources == null || audioSources.Length == 0)
            audioSources = GetComponentsInChildren<AudioSource>(true);

        if (lowPassFilter == null)
            lowPassFilter = GetComponentInChildren<AudioLowPassFilter>(true);

        ApplyAudioState(0f);
    }

    private void Update()
    {
        float targetWeight = opacityController != null
            ? Mathf.Clamp01(opacityController.EffectiveVisibility)
            : 1f;

        currentWeight = Mathf.Lerp(
            currentWeight,
            targetWeight,
            1f - Mathf.Exp(-fadeSpeed * Time.deltaTime)
        );

        ApplyAudioState(currentWeight);
    }

    private void ApplyAudioState(float weight)
    {
        if (audioSources != null)
        {
            for (int i = 0; i < audioSources.Length; i++)
            {
                AudioSource source = audioSources[i];
                if (source == null)
                    continue;

                source.volume = maxVolume * weight;

                if (weight > 0.01f && !source.isPlaying && source.clip != null)
                    source.Play();
                else if (weight <= 0.005f && source.isPlaying)
                    source.Pause();
            }
        }

        if (modulateLowPass && lowPassFilter != null)
        {
            lowPassFilter.cutoffFrequency = Mathf.Lerp(
                minCutoffFrequency,
                maxCutoffFrequency,
                weight * weight
            );
        }
    }
}
