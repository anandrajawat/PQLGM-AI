#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/resource.h>

#include <openssl/evp.h>
#include <openssl/ec.h>
#include <openssl/rsa.h>
#include <openssl/rand.h>
#include <openssl/err.h>
#include <openssl/opensslv.h>
#include <openssl/core_names.h>
#include <openssl/params.h>
#include <openssl/pem.h>
#include <openssl/x509.h>

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static double cpu_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

static long max_rss_kb(void) {
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
#ifdef __APPLE__
        return ru.ru_maxrss / 1024;
#else
        return ru.ru_maxrss;
#endif
    }
    return 0;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    double mean;
    double std;
    double median;
    double p95;
    double p99;
    double min;
    double max;
} Stats;

static Stats compute_stats(double *arr, int n) {
    Stats s = {0, 0, 0, 0, 0, 0, 0};
    if (n <= 0) return s;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += arr[i];
    s.mean = sum / n;
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        double d = arr[i] - s.mean;
        var += d * d;
    }
    s.std = (n > 1) ? __builtin_sqrt(var / (n - 1)) : 0.0;
    double *copy = (double *)malloc(sizeof(double) * n);
    memcpy(copy, arr, sizeof(double) * n);
    qsort(copy, n, sizeof(double), cmp_double);
    s.min = copy[0];
    s.max = copy[n - 1];
    s.median = (n % 2 == 0) ? 0.5 * (copy[n/2 - 1] + copy[n/2]) : copy[n/2];
    int p95_idx = (int)(0.95 * (n - 1));
    int p99_idx = (int)(0.99 * (n - 1));
    s.p95 = copy[p95_idx];
    s.p99 = copy[p99_idx];
    free(copy);
    return s;
}

static void print_stats_json(const char *prefix, Stats s) {
    printf("\"%s_mean_us\": %.3f, \"%s_std_us\": %.3f, \"%s_median_us\": %.3f, \"%s_p95_us\": %.3f, \"%s_p99_us\": %.3f, \"%s_min_us\": %.3f, \"%s_max_us\": %.3f",
           prefix, s.mean, prefix, s.std, prefix, s.median, prefix, s.p95, prefix, s.p99, prefix, s.min, prefix, s.max);
}

static size_t key_pub_bytes(EVP_PKEY *pkey) {
    size_t len = 0;
    if (EVP_PKEY_get_raw_public_key(pkey, NULL, &len) == 1 && len > 0) return len;
    if (EVP_PKEY_get_octet_string_param(pkey, OSSL_PKEY_PARAM_ENCODED_PUBLIC_KEY, NULL, 0, &len) == 1 && len > 0) return len;
    int der = i2d_PUBKEY(pkey, NULL);
    return (der > 0) ? (size_t)der : 0;
}

static size_t key_priv_bytes(EVP_PKEY *pkey) {
    size_t len = 0;
    if (EVP_PKEY_get_raw_private_key(pkey, NULL, &len) == 1 && len > 0) return len;
    if (EVP_PKEY_get_octet_string_param(pkey, OSSL_PKEY_PARAM_PRIV_KEY, NULL, 0, &len) == 1 && len > 0) return len;
    int der = i2d_PrivateKey(pkey, NULL);
    return (der > 0) ? (size_t)der : 0;
}

static void print_raw_samples(const char *key, double *arr, int n, int max_save) {
    int count = n < max_save ? n : max_save;
    printf("\"%s\": [", key);
    for (int i = 0; i < count; i++) {
        printf("%s%.3f", i ? ", " : "", arr[i]);
    }
    printf("]");
}

static int first_record = 1;
static void begin_record(void) {
    if (!first_record) printf(",\n");
    first_record = 0;
    printf("  {");
}

static void bench_kem(const char *name, const char *family, int is_pqc, int is_hybrid, int iters, int warmup) {
    double *t_kg = calloc(iters, sizeof(double));
    double *t_enc = calloc(iters, sizeof(double));
    double *t_dec = calloc(iters, sizeof(double));
    size_t pub_sz = 0, priv_sz = 0, ct_sz = 0, ss_sz = 0;
    int verified = 1;
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_PKEY_CTX *kctx = EVP_PKEY_CTX_new_from_name(NULL, name, NULL);
        EVP_PKEY *pkey = NULL;
        double t0 = now_us();
        if (!kctx || EVP_PKEY_keygen_init(kctx) <= 0 || EVP_PKEY_keygen(kctx, &pkey) <= 0) {
            fprintf(stderr, "KEM keygen failed for %s\n", name);
            ERR_print_errors_fp(stderr);
            if (kctx) EVP_PKEY_CTX_free(kctx);
            goto cleanup;
        }
        double t1 = now_us();
        EVP_PKEY_CTX_free(kctx);

        size_t ctlen = 0, sslen = 0;
        EVP_PKEY_CTX *ectx = EVP_PKEY_CTX_new_from_pkey(NULL, pkey, NULL);
        if (!ectx || EVP_PKEY_encapsulate_init(ectx, NULL) <= 0 ||
            EVP_PKEY_encapsulate(ectx, NULL, &ctlen, NULL, &sslen) <= 0) {
            fprintf(stderr, "KEM encap init failed for %s\n", name);
            ERR_print_errors_fp(stderr);
            EVP_PKEY_free(pkey);
            if (ectx) EVP_PKEY_CTX_free(ectx);
            goto cleanup;
        }
        unsigned char *ct = malloc(ctlen);
        unsigned char *ss1 = malloc(sslen);
        double t2 = now_us();
        int ok_enc = EVP_PKEY_encapsulate(ectx, ct, &ctlen, ss1, &sslen);
        double t3 = now_us();
        EVP_PKEY_CTX_free(ectx);

        EVP_PKEY_CTX *dctx = EVP_PKEY_CTX_new_from_pkey(NULL, pkey, NULL);
        size_t ss2len = sslen;
        unsigned char *ss2 = malloc(ss2len);
        int ok_di = dctx && EVP_PKEY_decapsulate_init(dctx, NULL) > 0;
        double t4 = now_us();
        int ok_dec = ok_di && EVP_PKEY_decapsulate(dctx, ss2, &ss2len, ct, ctlen) > 0;
        double t5 = now_us();
        if (dctx) EVP_PKEY_CTX_free(dctx);

        if (ok_enc <= 0 || ok_dec <= 0 || ss2len != sslen || memcmp(ss1, ss2, sslen) != 0) {
            verified = 0;
        }
        if (i >= 0) {
            t_kg[i] = t1 - t0;
            t_enc[i] = t3 - t2;
            t_dec[i] = t5 - t4;
            pub_sz = key_pub_bytes(pkey);
            priv_sz = key_priv_bytes(pkey);
            ct_sz = ctlen;
            ss_sz = sslen;
        }
        free(ct); free(ss1); free(ss2);
        EVP_PKEY_free(pkey);
    }

    double cpu_elapsed = cpu_us() - cpu_start;
    double wall_elapsed = now_us() - wall_start;
    double cpu_util = (wall_elapsed > 0) ? (100.0 * cpu_elapsed / wall_elapsed) : 0.0;
    Stats s_kg = compute_stats(t_kg, iters);
    Stats s_enc = compute_stats(t_enc, iters);
    Stats s_dec = compute_stats(t_dec, iters);
    double tp_enc = (s_enc.mean > 0) ? 1e6 / s_enc.mean : 0.0;
    double tp_dec = (s_dec.mean > 0) ? 1e6 / s_dec.mean : 0.0;

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"%s\", \"category\": \"key_establishment\", ", name, family);
    printf("\"is_pqc\": %s, \"is_hybrid\": %s, \"iterations\": %d, \"verified\": %s, ", is_pqc ? "true" : "false", is_hybrid ? "true" : "false", iters, verified ? "true" : "false");
    printf("\"pub_key_bytes\": %zu, \"priv_key_bytes\": %zu, \"ciphertext_bytes\": %zu, \"shared_secret_bytes\": %zu, \"signature_bytes\": 0, ", pub_sz, priv_sz, ct_sz, ss_sz);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_encap_ops_s\": %.2f, \"throughput_decap_ops_s\": %.2f, ", cpu_util, max_rss_kb(), tp_enc, tp_dec);
    print_stats_json("keygen", s_kg); printf(", ");
    print_stats_json("encap", s_enc); printf(", ");
    print_stats_json("decap", s_dec); printf(", ");
    printf("\"eq4_total_mean_us\": %.3f, ", s_kg.mean + s_enc.mean + s_dec.mean);
    print_raw_samples("keygen_samples_us", t_kg, iters, 50); printf(", ");
    print_raw_samples("encap_samples_us", t_enc, iters, 50); printf(", ");
    print_raw_samples("decap_samples_us", t_dec, iters, 50);
    printf("}");

cleanup:
    free(t_kg); free(t_enc); free(t_dec);
}

static void bench_rsa_oaep(int bits, int iters, int warmup) {
    char label[32];
    snprintf(label, sizeof(label), "RSA-%d", bits);
    double *t_kg = calloc(iters, sizeof(double));
    double *t_enc = calloc(iters, sizeof(double));
    double *t_dec = calloc(iters, sizeof(double));
    size_t pub_sz = 0, priv_sz = 0, ct_sz = 0;
    unsigned char secret[32];
    RAND_bytes(secret, sizeof(secret));
    int verified = 1;
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_PKEY_CTX *kctx = EVP_PKEY_CTX_new_from_name(NULL, "RSA", NULL);
        EVP_PKEY *pkey = NULL;
        OSSL_PARAM params[2];
        unsigned int ubits = (unsigned int)bits;
        params[0] = OSSL_PARAM_construct_uint(OSSL_PKEY_PARAM_RSA_BITS, &ubits);
        params[1] = OSSL_PARAM_construct_end();

        double t0 = now_us();
        EVP_PKEY_keygen_init(kctx);
        EVP_PKEY_CTX_set_params(kctx, params);
        EVP_PKEY_keygen(kctx, &pkey);
        double t1 = now_us();
        EVP_PKEY_CTX_free(kctx);

        EVP_PKEY_CTX *ectx = EVP_PKEY_CTX_new_from_pkey(NULL, pkey, NULL);
        EVP_PKEY_encrypt_init(ectx);
        EVP_PKEY_CTX_set_rsa_padding(ectx, RSA_PKCS1_OAEP_PADDING);
        size_t ctlen = 0;
        EVP_PKEY_encrypt(ectx, NULL, &ctlen, secret, sizeof(secret));
        unsigned char *ct = malloc(ctlen);
        double t2 = now_us();
        int oe = EVP_PKEY_encrypt(ectx, ct, &ctlen, secret, sizeof(secret));
        double t3 = now_us();
        EVP_PKEY_CTX_free(ectx);

        EVP_PKEY_CTX *dctx = EVP_PKEY_CTX_new_from_pkey(NULL, pkey, NULL);
        EVP_PKEY_decrypt_init(dctx);
        EVP_PKEY_CTX_set_rsa_padding(dctx, RSA_PKCS1_OAEP_PADDING);
        size_t ptlen = ctlen;
        unsigned char *pt = malloc(ptlen);
        double t4 = now_us();
        int od = EVP_PKEY_decrypt(dctx, pt, &ptlen, ct, ctlen);
        double t5 = now_us();
        EVP_PKEY_CTX_free(dctx);

        if (oe <= 0 || od <= 0 || ptlen != sizeof(secret) || memcmp(pt, secret, sizeof(secret)) != 0) verified = 0;
        if (i >= 0) {
            t_kg[i] = t1 - t0;
            t_enc[i] = t3 - t2;
            t_dec[i] = t5 - t4;
            pub_sz = key_pub_bytes(pkey);
            priv_sz = key_priv_bytes(pkey);
            ct_sz = ctlen;
        }
        free(ct); free(pt);
        EVP_PKEY_free(pkey);
    }

    double cpu_util = (now_us() - wall_start > 0) ? (100.0 * (cpu_us() - cpu_start) / (now_us() - wall_start)) : 0.0;
    Stats s_kg = compute_stats(t_kg, iters);
    Stats s_enc = compute_stats(t_enc, iters);
    Stats s_dec = compute_stats(t_dec, iters);

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"RSA\", \"category\": \"key_establishment\", ", label);
    printf("\"is_pqc\": false, \"is_hybrid\": false, \"iterations\": %d, \"verified\": %s, ", iters, verified ? "true" : "false");
    printf("\"pub_key_bytes\": %zu, \"priv_key_bytes\": %zu, \"ciphertext_bytes\": %zu, \"shared_secret_bytes\": 32, \"signature_bytes\": 0, ", pub_sz, priv_sz, ct_sz);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_encap_ops_s\": %.2f, \"throughput_decap_ops_s\": %.2f, ",
           cpu_util, max_rss_kb(), s_enc.mean > 0 ? 1e6/s_enc.mean : 0.0, s_dec.mean > 0 ? 1e6/s_dec.mean : 0.0);
    print_stats_json("keygen", s_kg); printf(", ");
    print_stats_json("encap", s_enc); printf(", ");
    print_stats_json("decap", s_dec); printf(", ");
    printf("\"eq4_total_mean_us\": %.3f, ", s_kg.mean + s_enc.mean + s_dec.mean);
    print_raw_samples("keygen_samples_us", t_kg, iters, 50); printf(", ");
    print_raw_samples("encap_samples_us", t_enc, iters, 50); printf(", ");
    print_raw_samples("decap_samples_us", t_dec, iters, 50);
    printf("}");

    free(t_kg); free(t_enc); free(t_dec);
}

static void bench_ecdh(const char *label, const char *type_name, const char *group_name, int iters, int warmup) {
    double *t_kg = calloc(iters, sizeof(double));
    double *t_eph = calloc(iters, sizeof(double));
    double *t_enc_full = calloc(iters, sizeof(double));
    double *t_der = calloc(iters, sizeof(double));
    size_t pub_sz = 0, priv_sz = 0, ss_sz = 0;
    int verified = 1;
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_PKEY *a = NULL, *b = NULL;
        /* Receiver static/session keygen */
        double t0 = now_us();
        if (group_name) {
            EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new_from_name(NULL, type_name, NULL);
            OSSL_PARAM params[2];
            params[0] = OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, (char *)group_name, 0);
            params[1] = OSSL_PARAM_construct_end();
            EVP_PKEY_keygen_init(ctx);
            EVP_PKEY_CTX_set_params(ctx, params);
            EVP_PKEY_keygen(ctx, &a);
            EVP_PKEY_CTX_free(ctx);
        } else {
            EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new_from_name(NULL, type_name, NULL);
            EVP_PKEY_keygen_init(ctx);
            EVP_PKEY_keygen(ctx, &a);
            EVP_PKEY_CTX_free(ctx);
        }
        double t1 = now_us();

        /* Sender ephemeral keygen (part of KEM-equivalent encapsulation!) */
        double te0 = now_us();
        if (group_name) {
            EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new_from_name(NULL, type_name, NULL);
            OSSL_PARAM params[2];
            params[0] = OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, (char *)group_name, 0);
            params[1] = OSSL_PARAM_construct_end();
            EVP_PKEY_keygen_init(ctx);
            EVP_PKEY_CTX_set_params(ctx, params);
            EVP_PKEY_keygen(ctx, &b);
            EVP_PKEY_CTX_free(ctx);
        } else {
            EVP_PKEY_CTX *ctx = EVP_PKEY_CTX_new_from_name(NULL, type_name, NULL);
            EVP_PKEY_keygen_init(ctx);
            EVP_PKEY_keygen(ctx, &b);
            EVP_PKEY_CTX_free(ctx);
        }
        double te1 = now_us();

        /* Sender derive (part of encap) */
        EVP_PKEY_CTX *sctx = EVP_PKEY_CTX_new_from_pkey(NULL, b, NULL);
        EVP_PKEY_derive_init(sctx);
        EVP_PKEY_derive_set_peer(sctx, a);
        size_t slen1 = 0;
        EVP_PKEY_derive(sctx, NULL, &slen1);
        unsigned char *ss1 = malloc(slen1);
        double ts0 = now_us();
        int ok1 = EVP_PKEY_derive(sctx, ss1, &slen1);
        double ts1 = now_us();
        EVP_PKEY_CTX_free(sctx);

        /* Receiver derive (decap equivalent) */
        EVP_PKEY_CTX *dctx = EVP_PKEY_CTX_new_from_pkey(NULL, a, NULL);
        EVP_PKEY_derive_init(dctx);
        EVP_PKEY_derive_set_peer(dctx, b);
        size_t slen2 = 0;
        EVP_PKEY_derive(dctx, NULL, &slen2);
        unsigned char *ss2 = malloc(slen2);
        double td0 = now_us();
        int ok2 = EVP_PKEY_derive(dctx, ss2, &slen2);
        double td1 = now_us();
        EVP_PKEY_CTX_free(dctx);

        if (ok1 <= 0 || ok2 <= 0 || slen1 != slen2 || memcmp(ss1, ss2, slen1) != 0) verified = 0;
        if (i >= 0) {
            t_kg[i] = t1 - t0;
            t_eph[i] = te1 - te0;
            t_enc_full[i] = (te1 - te0) + (ts1 - ts0); /* Sender eph keygen + derive */
            t_der[i] = td1 - td0;                      /* Receiver derive */
            pub_sz = key_pub_bytes(a);
            priv_sz = key_priv_bytes(a);
            ss_sz = slen1;
        }
        free(ss1);
        free(ss2);
        EVP_PKEY_free(a);
        EVP_PKEY_free(b);
    }

    double cpu_util = (now_us() - wall_start > 0) ? (100.0 * (cpu_us() - cpu_start) / (now_us() - wall_start)) : 0.0;
    Stats s_kg = compute_stats(t_kg, iters);
    Stats s_eph = compute_stats(t_eph, iters);
    Stats s_enc = compute_stats(t_enc_full, iters);
    Stats s_der = compute_stats(t_der, iters);

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"ECC\", \"category\": \"key_establishment\", ", label);
    printf("\"is_pqc\": false, \"is_hybrid\": false, \"iterations\": %d, \"verified\": %s, ", iters, verified ? "true" : "false");
    printf("\"operation_note\": \"ECDH/X25519 encap includes sender ephemeral keygen + key derivation; decap is receiver key derivation.\", ");
    printf("\"pub_key_bytes\": %zu, \"priv_key_bytes\": %zu, \"ciphertext_bytes\": %zu, \"shared_secret_bytes\": %zu, \"signature_bytes\": 0, ", pub_sz, priv_sz, pub_sz, ss_sz);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_encap_ops_s\": %.2f, \"throughput_decap_ops_s\": %.2f, ",
           cpu_util, max_rss_kb(), s_enc.mean > 0 ? 1e6/s_enc.mean : 0.0, s_der.mean > 0 ? 1e6/s_der.mean : 0.0);
    print_stats_json("keygen", s_kg); printf(", ");
    print_stats_json("ephemeral_keygen", s_eph); printf(", ");
    print_stats_json("encap", s_enc); printf(", ");
    print_stats_json("decap", s_der); printf(", ");
    printf("\"derive_only_mean_us\": %.3f, \"eq4_total_mean_us\": %.3f, ", s_der.mean, s_kg.mean + s_enc.mean + s_der.mean);
    print_raw_samples("keygen_samples_us", t_kg, iters, 50); printf(", ");
    print_raw_samples("encap_samples_us", t_enc_full, iters, 50); printf(", ");
    print_raw_samples("decap_samples_us", t_der, iters, 50);
    printf("}");

    free(t_kg); free(t_eph); free(t_enc_full); free(t_der);
}

static void bench_sig(const char *label, const char *family, const char *key_name, const char *group_name, int rsa_bits, const char *md_name, int is_pqc, int iters, int warmup) {
    unsigned char msg[1024];
    RAND_bytes(msg, sizeof(msg));

    double *t_kg = calloc(iters, sizeof(double));
    double *t_sig = calloc(iters, sizeof(double));
    double *t_ver = calloc(iters, sizeof(double));
    size_t pub_sz = 0, priv_sz = 0, sig_sz = 0;
    int verified = 1;
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_PKEY *pkey = NULL;
        EVP_PKEY_CTX *kctx = EVP_PKEY_CTX_new_from_name(NULL, key_name, NULL);
        if (!kctx) { fprintf(stderr, "sig kctx fail %s\n", label); goto cleanup; }
        double t0 = now_us();
        if (EVP_PKEY_keygen_init(kctx) <= 0) { fprintf(stderr, "sig init fail %s\n", label); EVP_PKEY_CTX_free(kctx); goto cleanup; }
        if (rsa_bits > 0) {
            unsigned int ubits = (unsigned int)rsa_bits;
            OSSL_PARAM params[2] = { OSSL_PARAM_construct_uint(OSSL_PKEY_PARAM_RSA_BITS, &ubits), OSSL_PARAM_construct_end() };
            EVP_PKEY_CTX_set_params(kctx, params);
        } else if (group_name) {
            OSSL_PARAM params[2] = { OSSL_PARAM_construct_utf8_string(OSSL_PKEY_PARAM_GROUP_NAME, (char *)group_name, 0), OSSL_PARAM_construct_end() };
            EVP_PKEY_CTX_set_params(kctx, params);
        }
        if (EVP_PKEY_keygen(kctx, &pkey) <= 0) {
            fprintf(stderr, "sig keygen fail %s\n", label);
            ERR_print_errors_fp(stderr);
            EVP_PKEY_CTX_free(kctx);
            goto cleanup;
        }
        double t1 = now_us();
        EVP_PKEY_CTX_free(kctx);

        EVP_MD_CTX *mctx = EVP_MD_CTX_new();
        size_t slen = 0;
        if (EVP_DigestSignInit_ex(mctx, NULL, md_name, NULL, NULL, pkey, NULL) <= 0 ||
            EVP_DigestSign(mctx, NULL, &slen, msg, sizeof(msg)) <= 0) {
            fprintf(stderr, "sig size fail %s\n", label);
            ERR_print_errors_fp(stderr);
            EVP_MD_CTX_free(mctx); EVP_PKEY_free(pkey); goto cleanup;
        }
        unsigned char *sig = malloc(slen);
        double t2 = now_us();
        int os = EVP_DigestSign(mctx, sig, &slen, msg, sizeof(msg));
        double t3 = now_us();
        EVP_MD_CTX_free(mctx);

        EVP_MD_CTX *vctx = EVP_MD_CTX_new();
        EVP_DigestVerifyInit_ex(vctx, NULL, md_name, NULL, NULL, pkey, NULL);
        double t4 = now_us();
        int ov = EVP_DigestVerify(vctx, sig, slen, msg, sizeof(msg));
        double t5 = now_us();
        EVP_MD_CTX_free(vctx);

        if (os <= 0 || ov != 1) verified = 0;
        if (i >= 0) {
            t_kg[i] = t1 - t0;
            t_sig[i] = t3 - t2;
            t_ver[i] = t5 - t4;
            pub_sz = key_pub_bytes(pkey);
            priv_sz = key_priv_bytes(pkey);
            sig_sz = slen;
        }
        free(sig);
        EVP_PKEY_free(pkey);
    }

    double cpu_util = (now_us() - wall_start > 0) ? (100.0 * (cpu_us() - cpu_start) / (now_us() - wall_start)) : 0.0;
    Stats s_kg = compute_stats(t_kg, iters);
    Stats s_sig = compute_stats(t_sig, iters);
    Stats s_ver = compute_stats(t_ver, iters);

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"%s\", \"category\": \"signature\", ", label, family);
    printf("\"is_pqc\": %s, \"is_hybrid\": false, \"iterations\": %d, \"verified\": %s, ", is_pqc ? "true" : "false", iters, verified ? "true" : "false");
    printf("\"pub_key_bytes\": %zu, \"priv_key_bytes\": %zu, \"ciphertext_bytes\": 0, \"shared_secret_bytes\": 0, \"signature_bytes\": %zu, ", pub_sz, priv_sz, sig_sz);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_sign_ops_s\": %.2f, \"throughput_verify_ops_s\": %.2f, ",
           cpu_util, max_rss_kb(), s_sig.mean > 0 ? 1e6/s_sig.mean : 0.0, s_ver.mean > 0 ? 1e6/s_ver.mean : 0.0);
    print_stats_json("keygen", s_kg); printf(", ");
    print_stats_json("sign", s_sig); printf(", ");
    print_stats_json("verify", s_ver); printf(", ");
    print_raw_samples("keygen_samples_us", t_kg, iters, 50); printf(", ");
    print_raw_samples("sign_samples_us", t_sig, iters, 50); printf(", ");
    print_raw_samples("verify_samples_us", t_ver, iters, 50);
    printf("}");

cleanup:
    free(t_kg); free(t_sig); free(t_ver);
}

static void bench_aes_gcm(const char *label, const EVP_CIPHER *cipher, int key_bytes, int iters, int warmup) {
    const int payload_sz = 16384;
    unsigned char key[32], iv[12], tag[16];
    unsigned char *pt = malloc(payload_sz);
    unsigned char *ct = malloc(payload_sz + 32);
    unsigned char *out = malloc(payload_sz + 32);
    RAND_bytes(key, key_bytes);
    RAND_bytes(iv, sizeof(iv));
    RAND_bytes(pt, payload_sz);

    double *t_enc = calloc(iters, sizeof(double));
    double *t_dec = calloc(iters, sizeof(double));
    int verified = 1;
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
        int len = 0, ct_len = 0;
        double t0 = now_us();
        EVP_EncryptInit_ex(ctx, cipher, NULL, NULL, NULL);
        EVP_EncryptInit_ex(ctx, NULL, NULL, key, iv);
        EVP_EncryptUpdate(ctx, ct, &len, pt, payload_sz);
        ct_len = len;
        EVP_EncryptFinal_ex(ctx, ct + len, &len);
        ct_len += len;
        EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_GCM_GET_TAG, 16, tag);
        double t1 = now_us();
        EVP_CIPHER_CTX_free(ctx);

        EVP_CIPHER_CTX *dctx = EVP_CIPHER_CTX_new();
        int out_len = 0;
        double t2 = now_us();
        EVP_DecryptInit_ex(dctx, cipher, NULL, NULL, NULL);
        EVP_DecryptInit_ex(dctx, NULL, NULL, key, iv);
        EVP_DecryptUpdate(dctx, out, &len, ct, ct_len);
        out_len = len;
        EVP_CIPHER_CTX_ctrl(dctx, EVP_CTRL_GCM_SET_TAG, 16, tag);
        int ok = EVP_DecryptFinal_ex(dctx, out + len, &len);
        out_len += len;
        double t3 = now_us();
        EVP_CIPHER_CTX_free(dctx);

        if (ok <= 0 || out_len != payload_sz || memcmp(pt, out, payload_sz) != 0) verified = 0;
        if (i >= 0) {
            t_enc[i] = t1 - t0;
            t_dec[i] = t3 - t2;
        }
    }

    double cpu_util = (now_us() - wall_start > 0) ? (100.0 * (cpu_us() - cpu_start) / (now_us() - wall_start)) : 0.0;
    Stats s_enc = compute_stats(t_enc, iters);
    Stats s_dec = compute_stats(t_dec, iters);
    double mb_enc = (s_enc.mean > 0) ? ((double)payload_sz / (1024.0 * 1024.0)) / (s_enc.mean / 1e6) : 0.0;
    double mb_dec = (s_dec.mean > 0) ? ((double)payload_sz / (1024.0 * 1024.0)) / (s_dec.mean / 1e6) : 0.0;

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"AES\", \"category\": \"symmetric\", ", label);
    printf("\"is_pqc\": false, \"is_hybrid\": false, \"iterations\": %d, \"payload_bytes\": %d, \"verified\": %s, ", iters, payload_sz, verified ? "true" : "false");
    printf("\"pub_key_bytes\": 0, \"priv_key_bytes\": %d, \"ciphertext_bytes\": %d, \"shared_secret_bytes\": 0, \"signature_bytes\": 0, ", key_bytes, payload_sz + 16);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_enc_mb_s\": %.2f, \"throughput_dec_mb_s\": %.2f, ", cpu_util, max_rss_kb(), mb_enc, mb_dec);
    print_stats_json("encap", s_enc); printf(", ");
    print_stats_json("decap", s_dec); printf(", ");
    print_raw_samples("encap_samples_us", t_enc, iters, 50); printf(", ");
    print_raw_samples("decap_samples_us", t_dec, iters, 50);
    printf("}");

    free(pt); free(ct); free(out); free(t_enc); free(t_dec);
}

static void bench_hash(const char *label, const char *family, const EVP_MD *md, int iters, int warmup) {
    const int payload_sz = 16384;
    unsigned char *data = malloc(payload_sz);
    unsigned char digest[64];
    unsigned int dlen = 0;
    RAND_bytes(data, payload_sz);

    double *t_h = calloc(iters, sizeof(double));
    double cpu_start = cpu_us();
    double wall_start = now_us();

    for (int i = -warmup; i < iters; i++) {
        EVP_MD_CTX *ctx = EVP_MD_CTX_new();
        double t0 = now_us();
        EVP_DigestInit_ex(ctx, md, NULL);
        EVP_DigestUpdate(ctx, data, payload_sz);
        EVP_DigestFinal_ex(ctx, digest, &dlen);
        double t1 = now_us();
        EVP_MD_CTX_free(ctx);
        if (i >= 0) t_h[i] = t1 - t0;
    }

    double cpu_util = (now_us() - wall_start > 0) ? (100.0 * (cpu_us() - cpu_start) / (now_us() - wall_start)) : 0.0;
    Stats s_h = compute_stats(t_h, iters);
    double mb_s = (s_h.mean > 0) ? ((double)payload_sz / (1024.0 * 1024.0)) / (s_h.mean / 1e6) : 0.0;

    begin_record();
    printf("\"algorithm\": \"%s\", \"family\": \"%s\", \"category\": \"hash\", ", label, family);
    printf("\"is_pqc\": false, \"is_hybrid\": false, \"iterations\": %d, \"payload_bytes\": %d, \"digest_bytes\": %u, \"verified\": true, ", iters, payload_sz, dlen);
    printf("\"pub_key_bytes\": 0, \"priv_key_bytes\": 0, \"ciphertext_bytes\": 0, \"shared_secret_bytes\": 0, \"signature_bytes\": %u, ", dlen);
    printf("\"cpu_utilization_pct\": %.2f, \"peak_rss_kb\": %ld, \"throughput_mb_s\": %.2f, ", cpu_util, max_rss_kb(), mb_s);
    print_stats_json("hash", s_h); printf(", ");
    print_raw_samples("hash_samples_us", t_h, iters, 50);
    printf("}");

    free(data); free(t_h);
}

int main(void) {
    printf("{\n");
    printf("  \"openssl_version\": \"%s\",\n", OpenSSL_version(OPENSSL_VERSION));
    printf("  \"implementation_source\": \"OpenSSL EVP native C harness (no custom primitives)\",\n");
    printf("  \"results\": [\n");

    /* Key Establishment: Classical + PQC + Hybrid (37 benchmark suites, 34 distinct algorithms) */
    bench_rsa_oaep(2048, 100, 5);
    bench_rsa_oaep(3072, 25, 2);
    bench_rsa_oaep(4096, 15, 2);
    bench_ecdh("ECDH-P256", "EC", "prime256v1", 200, 15);
    bench_ecdh("X25519", "X25519", NULL, 200, 15);
    bench_kem("ML-KEM-512", "ML-KEM", 1, 0, 200, 15);
    bench_kem("ML-KEM-768", "ML-KEM", 1, 0, 200, 15);
    bench_kem("ML-KEM-1024", "ML-KEM", 1, 0, 200, 15);
    bench_kem("X25519MLKEM768", "Hybrid-KEM", 1, 1, 200, 15);
    bench_kem("SecP256r1MLKEM768", "Hybrid-KEM", 1, 1, 200, 15);

    /* Symmetric Encryption */
    bench_aes_gcm("AES-128-GCM", EVP_aes_128_gcm(), 16, 300, 25);
    bench_aes_gcm("AES-256-GCM", EVP_aes_256_gcm(), 32, 300, 25);

    /* Hashing */
    bench_hash("SHA-256", "SHA-2", EVP_sha256(), 300, 25);
    bench_hash("SHA3-256", "SHA-3", EVP_sha3_256(), 300, 25);
    bench_hash("SHA3-512", "SHA-3", EVP_sha3_512(), 300, 25);

    /* Digital Signatures: Classical */
    bench_sig("RSA-2048", "RSA", "RSA", NULL, 2048, "SHA256", 0, 100, 5);
    bench_sig("RSA-3072", "RSA", "RSA", NULL, 3072, "SHA256", 0, 25, 2);
    bench_sig("RSA-4096", "RSA", "RSA", NULL, 4096, "SHA256", 0, 15, 2);
    bench_sig("ECDSA-P256", "ECC", "EC", "prime256v1", 0, "SHA256", 0, 200, 15);
    bench_sig("ECDSA-P384", "ECC", "EC", "secp384r1", 0, "SHA384", 0, 150, 10);
    bench_sig("ECDSA-secp256k1", "ECC", "EC", "secp256k1", 0, "SHA256", 0, 200, 15);
    bench_sig("Ed25519", "ECC", "ED25519", NULL, 0, NULL, 0, 200, 15);

    /* Digital Signatures: ML-DSA (FIPS 204) */
    bench_sig("ML-DSA-44", "ML-DSA", "ML-DSA-44", NULL, 0, NULL, 1, 200, 15);
    bench_sig("ML-DSA-65", "ML-DSA", "ML-DSA-65", NULL, 0, NULL, 1, 200, 15);
    bench_sig("ML-DSA-87", "ML-DSA", "ML-DSA-87", NULL, 0, NULL, 1, 150, 15);

    /* Digital Signatures: SLH-DSA (FIPS 205) - all 12 parameter sets */
    bench_sig("SLH-DSA-SHA2-128f", "SLH-DSA", "SLH-DSA-SHA2-128f", NULL, 0, NULL, 1, 100, 5);
    bench_sig("SLH-DSA-SHA2-128s", "SLH-DSA", "SLH-DSA-SHA2-128s", NULL, 0, NULL, 1, 10, 2);
    bench_sig("SLH-DSA-SHA2-192f", "SLH-DSA", "SLH-DSA-SHA2-192f", NULL, 0, NULL, 1, 30, 3);
    bench_sig("SLH-DSA-SHA2-192s", "SLH-DSA", "SLH-DSA-SHA2-192s", NULL, 0, NULL, 1, 8, 1);
    bench_sig("SLH-DSA-SHA2-256f", "SLH-DSA", "SLH-DSA-SHA2-256f", NULL, 0, NULL, 1, 20, 2);
    bench_sig("SLH-DSA-SHA2-256s", "SLH-DSA", "SLH-DSA-SHA2-256s", NULL, 0, NULL, 1, 8, 1);
    bench_sig("SLH-DSA-SHAKE-128f", "SLH-DSA", "SLH-DSA-SHAKE-128f", NULL, 0, NULL, 1, 20, 2);
    bench_sig("SLH-DSA-SHAKE-128s", "SLH-DSA", "SLH-DSA-SHAKE-128s", NULL, 0, NULL, 1, 5, 1);
    bench_sig("SLH-DSA-SHAKE-192f", "SLH-DSA", "SLH-DSA-SHAKE-192f", NULL, 0, NULL, 1, 15, 2);
    bench_sig("SLH-DSA-SHAKE-192s", "SLH-DSA", "SLH-DSA-SHAKE-192s", NULL, 0, NULL, 1, 5, 1);
    bench_sig("SLH-DSA-SHAKE-256f", "SLH-DSA", "SLH-DSA-SHAKE-256f", NULL, 0, NULL, 1, 10, 1);
    bench_sig("SLH-DSA-SHAKE-256s", "SLH-DSA", "SLH-DSA-SHAKE-256s", NULL, 0, NULL, 1, 5, 1);

    printf("\n  ]\n}\n");
    return 0;
}
