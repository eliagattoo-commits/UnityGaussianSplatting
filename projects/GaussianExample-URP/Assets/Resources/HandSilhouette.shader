Shader "GlimpseOfAMemory/HandSilhouette"
{
    Properties
    {
        _RimColor ("Border Color", Color) = (1, 1, 1, 0.96)
        _FillColor ("Fill Color", Color) = (0.02, 0.02, 0.03, 0.78)
        _RimPower ("Border Falloff", Range(0.5, 6.0)) = 2.6
        _BorderSharpness ("Border Threshold", Range(0.05, 0.95)) = 0.42
        _Opacity ("Opacity", Range(0, 1)) = 1.0
    }

    SubShader
    {
        Tags
        {
            "RenderPipeline" = "UniversalPipeline"
            "RenderType" = "Transparent"
            "Queue" = "Transparent+50"
        }

        // Pass 1: Depth prepass writes outer shell depth so overlapping hand joints have zero internal seams.
        Pass
        {
            Name "DepthPrepass"
            ColorMask 0
            ZWrite On
            ZTest LEqual
            Cull Back

            HLSLPROGRAM
            #pragma vertex vertDepth
            #pragma fragment fragDepth
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings vertDepth(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionHCS = TransformObjectToHClip(input.positionOS.xyz);
                return output;
            }

            half4 fragDepth(Varyings input) : SV_Target
            {
                return 0;
            }
            ENDHLSL
        }

        // Pass 2: Meta Quest Pro style minimal black silhouette with crisp white outer border.
        Pass
        {
            Name "SilhouetteForward"
            Tags { "LightMode" = "UniversalForward" }
            ZWrite Off
            ZTest Equal
            Cull Back
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionHCS : SV_POSITION;
                float3 positionWS : TEXCOORD0;
                float3 normalWS : TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            CBUFFER_START(UnityPerMaterial)
                half4 _RimColor;
                half4 _FillColor;
                half _RimPower;
                half _BorderSharpness;
                half _Opacity;
            CBUFFER_END

            Varyings vert(Attributes input)
            {
                Varyings output;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);

                output.positionWS = TransformObjectToWorld(input.positionOS.xyz);
                output.positionHCS = TransformWorldToHClip(output.positionWS);
                output.normalWS = TransformObjectToWorldNormal(input.normalOS);
                return output;
            }

            half4 frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);

                float3 normalWS = normalize(input.normalWS);
                float3 viewDirWS = normalize(GetWorldSpaceViewDir(input.positionWS));
                float fresnel = pow(saturate(1.0 - saturate(dot(normalWS, viewDirWS))), _RimPower);
                float border = smoothstep(_BorderSharpness - 0.12, _BorderSharpness + 0.12, fresnel);

                half3 color = lerp(_FillColor.rgb, _RimColor.rgb, border);
                half alpha = lerp(_FillColor.a, _RimColor.a, border) * _Opacity;
                return half4(color, alpha);
            }
            ENDHLSL
        }
    }
}
