import time
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import copy
from sklearn.metrics import (
    roc_auc_score, precision_recall_fscore_support,
    roc_curve, precision_recall_curve
)

# Create folders for plots
os.makedirs("plots/roc", exist_ok=True)
os.makedirs("plots/pr", exist_ok=True)

# Tracking
best_auc_roc = 0.0
best_model_wts = None
history = {'train': [], 'val': [], 'auc_roc': []}
epoch_durations = []

# Early stopping config
early_stop_counter = 0
patience = 5
min_delta = 0.0005
alpha = 0.1 # Supervised loss weight (adjust between 0.01 and 0.1 based on performance)

if model and SCALER:
    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        print(f"\n=== Epoch {epoch}/{EPOCHS} ===")
        kld_weight = compute_kld_weight(epoch, total_epochs, max_weight=2e-2, sharpness=4))

        # --- Training Phase ---
        model.train()
        train_loss_accum = 0.0
        train_samples = 0

        try:
            reader = pd.read_csv(train_file, chunksize=CHUNK_SIZE)
        except FileNotFoundError:
            print(f"Error: {train_file} not found.")
            break

        for chunk_idx, chunk in enumerate(reader):
            if 'y' in chunk.columns:
                labels = chunk['y'].apply(lambda x: 1 if x > 0 else 0).values
                chunk = chunk.drop(columns=['y'], errors='ignore')
            else:
                labels = np.zeros(len(chunk))

            try:
                feat = chunk[FEATURES_NUM].apply(pd.to_numeric, errors='coerce').dropna()
            except KeyError:
                missing = [c for c in FEATURES_NUM if c not in chunk.columns]
                print(f"Train chunk {chunk_idx}: missing columns {missing}")
                continue
            if feat.empty:
                print(f"Train chunk {chunk_idx}: no valid rows.")
                continue

            X_num = feat.astype(np.float32).values
            arr = SCALER.transform(X_num)
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            dataset = torch.from_numpy(arr).float()
            loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

            for i, batch in enumerate(tqdm(loader, desc="Training", leave=False)):
                x = batch.to(DEVICE)
                x = x + 0.01 * torch.randn_like(x)  # ← Add noise to input

                # Discriminator update
                if True:
                    mu, logvar = model.encoder(x)
                    z_encoded = reparameterize(mu, logvar).detach()
                    z_prior = torch.randn_like(z_encoded)
                    c_real = model.discriminator(z_encoded)
                    c_fake = model.discriminator(z_prior)
                    gp = gradient_penalty(model.discriminator, z_encoded, z_prior, DEVICE)
                    loss_d = c_fake.mean() - c_real.mean() + lambda_gp * gp

                    # Optional supervised loss (requires non-zero labels)
                    if 'y' in chunk.columns:
                        label_chunk = chunk.loc[feat.index, 'y'].apply(lambda x: 1 if x > 0 else 0).values
                        label_chunk = (label_chunk > 0).astype(np.float32)  # binary labels
                        label_tensor = torch.from_numpy(label_chunk).float()
                    else:
                        label_tensor = torch.zeros(len(feat))  # if missing, treat as unsupervised
                    label_batch = label_tensor[i * BATCH_SIZE: (i + 1) * BATCH_SIZE].to(DEVICE)

                    d_out = model.discriminator(z_encoded).squeeze()
                    loss_sup = focal_loss(d_out, label_batch)
                    loss_d_total = loss_d + alpha * loss_sup  # Remove + alpha * loss_sup


                    opt_disc.zero_grad()
                    loss_d_total.backward()
                    opt_disc.step()

                # VAE-GAN update
                recon, mu, logvar, z_enc, c_enc = model(x)
                total_vae, rec_l, kld_l = vae_loss(recon, x, mu, logvar)
                adv_l = -c_enc.mean()
                loss_vae = rec_weight * rec_l + kld_weight * kld_l + adv_weight * adv_l

                # --- Supervised classifier loss ---
                if torch.any(label_batch > 0):  # only if anomaly labels present
                    clf_logits = clf_head(z_enc.detach())  # Detach so gradients don't flow into encoder
                    sup_loss = F.binary_cross_entropy_with_logits(clf_logits, label_batch)
                    loss_vae += alpha * sup_loss
                
                    opt_clf.zero_grad()
                    sup_loss.backward(retain_graph=True)
                    opt_clf.step()

                optimizer.zero_grad()
                loss_vae.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                # Log LR
                current_lr = scheduler.get_last_lr()[0]
                with open("lr_log", "a") as f_lr:
                    f_lr.write(f"Epoch {epoch}, Batch {i}, LR: {current_lr:.8f}\n")

                train_loss_accum += loss_vae.item() * x.size(0)
                train_samples += x.size(0)

            del dataset, loader, arr, chunk
            gc.collect()
            torch.cuda.empty_cache()

        epoch_train_loss = train_loss_accum / train_samples if train_samples else float('inf')
        history['train'].append(epoch_train_loss)
        print(f"Avg train loss: {epoch_train_loss:.6f}")
        print(f"KLD: {kld_l.item():.4f}, kld_weight: {kld_weight:.4f}, Weighted KLD: {(kld_weight * kld_l.item()):.4f} Adv loss: {adv_l}")

        # --- Validation Phase ---
        model.eval()
        val_loss_accum = 0.0
        val_samples = 0
        all_errors = []
        all_labels = []
        X_val_all = []
        y_val_all = []

        try:
            reader = pd.read_csv(val_file, chunksize=CHUNK_SIZE)
        except FileNotFoundError:
            print(f"Error: {val_file} not found.")
            continue

        with torch.no_grad():
            for chunk_idx, chunk in enumerate(reader):
                if 'y' not in chunk.columns:
                    print(f"Val chunk {chunk_idx}: missing 'y' column.")
                    continue
                try:
                    feat = chunk[FEATURES_NUM + ['y']].apply(pd.to_numeric, errors='coerce').dropna()
                except KeyError:
                    missing = [c for c in FEATURES_NUM + ['y'] if c not in chunk.columns]
                    print(f"Val chunk {chunk_idx}: missing columns {missing}")
                    continue
                if feat.empty:
                    continue

                X_num = feat[FEATURES_NUM].astype(np.float32).values
                labels = feat['y'].values
                labels = [1 if x > 0 else 0 for x in labels]

                X_val_all.append(X_num)
                y_val_all.extend(labels)

                arr = SCALER.transform(X_num)
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
                dataset = torch.from_numpy(arr).float()
                loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

                for i, batch in enumerate(tqdm(loader, desc="Validation", leave=False)):
                    x = batch.to(DEVICE)
                    recon, mu, logvar, z_enc, c_enc = model(x)
                    total_vae, rec_l, kld_l = vae_loss(recon, x, mu, logvar)
                    loss_vae = rec_weight * rec_l + kld_weight * kld_l
                    val_loss_accum += loss_vae.item() * x.size(0)
                    val_samples += x.size(0)

                    errors = torch.sum(torch.abs(recon - x), dim=1).cpu().numpy()
                    batch_labels = labels[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
                    all_errors.extend(errors)
                    all_labels.extend(batch_labels[:len(errors)])

                del batch, dataset, loader, arr, chunk
                gc.collect()
                torch.cuda.empty_cache()

        epoch_val_loss = val_loss_accum / val_samples if val_samples else float('inf')
        history['val'].append(epoch_val_loss)
        print(f"Avg val loss: {epoch_val_loss:.6f}")

        # Metrics
        all_errors = np.array(all_errors)
        all_labels = np.array(all_labels)
        
        X_val_np = np.vstack(X_val_all)
        y_val_np = np.array(y_val_all)
        plot_latent_space(model, X_val=X_val_np, y_val=y_val_np, scaler=SCALER, epoch=epoch)

        if len(np.unique(all_labels)) == 2:
            auc_roc = roc_auc_score(all_labels, all_errors)
            print(f"AUC-ROC: {auc_roc:.4f}")
            history['auc_roc'].append(auc_roc)

            if auc_roc > best_auc_roc:
                best_auc_roc = auc_roc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(best_model_wts, "best_model.pt")
                print("New best model weights saved based on AUC-ROC.")

            # Thresholding
            normal_errors = all_errors[all_labels == 0]
            thresholds = [80, 85, 88, 89]

            # Plot error histogram
            plt.figure()
            plt.hist(all_errors[all_labels == 0], bins=50, alpha=0.6, label='Benign')
            plt.hist(all_errors[all_labels == 1], bins=50, alpha=0.6, label='Anomaly')

            plt.legend()
            plt.title("Reconstruction Error Histogram")
            plt.xlabel("Reconstruction Error")
            plt.ylabel("Count")
            plt.savefig("plots/error_histogram.png")
            plt.close()
            
            if len(np.unique(all_labels)) > 1:
                auc_roc = roc_auc_score(all_labels, all_errors)
                history['auc_roc'].append(auc_roc)
            
                for t in thresholds:
                    # print(f"Expirement with threshold: {t}")
                    threshold = np.percentile(normal_errors, t)
                    predictions = (all_errors > threshold).astype(int)
            
                    precision, recall, f1, _ = precision_recall_fscore_support(
                        all_labels, predictions, average='binary', zero_division=0
                    )
                    fpr, tpr, _ = roc_curve(all_labels, all_errors)
                    prec_curve, rec_curve, _ = precision_recall_curve(all_labels, all_errors)
            
                    # Plot ROC Curve
                    plt.figure()
                    plt.plot(fpr, tpr, label=f"AUC = {auc_roc:.4f}")
                    plt.xlabel('False Positive Rate')
                    plt.ylabel('True Positive Rate')
                    plt.title(f'ROC Curve (Threshold: {t}th pct) - Epoch {epoch}')
                    plt.legend()
                    plt.savefig(f"plots/roc/roc_epoch_{epoch}_th{t}.png")
                    plt.close()
            
                    # Plot Precision-Recall Curve
                    plt.figure()
                    plt.plot(rec_curve, prec_curve)
                    plt.xlabel('Recall')
                    plt.ylabel('Precision')
                    plt.title(f'PR Curve (Threshold: {t}th pct) - Epoch {epoch}')
                    plt.savefig(f"plots/pr/pr_epoch_{epoch}_th{t}.png")
                    plt.close()
            
                    # Optional: Print for best threshold or log
                    print(f"[T{t}] Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}, AUC-ROC: {auc_roc:.4f}")
            else:
                print("Cannot compute AUC-ROC: only one class present.")
                auc_roc = 0.0
                history['auc_roc'].append(auc_roc)
            
            # === Early Stopping ===
            if auc_roc - best_auc_roc < min_delta:
                early_stop_counter += 1
                if early_stop_counter >= patience:
                    print(f"Early stopping at epoch {epoch} due to no AUC-ROC improvement.")
                    break
            else:
                early_stop_counter = 0
                best_auc_roc = auc_roc
                torch.save(model_base.state_dict(), "best_model.pth")
                print("✅ New best model saved based on AUC-ROC.")

        # Logging
        epoch_duration = time.time() - start_time
        epoch_durations.append(epoch_duration)
        avg_time = sum(epoch_durations) / len(epoch_durations)
        est_remain = (EPOCHS - epoch) * avg_time / 60
        current_lr = scheduler.get_last_lr()[0]

        with open("training_log", "a") as f:
            f.write(f"\n🧾 Epoch {epoch}/{EPOCHS}\n")
            f.write(f"Train Loss: {epoch_train_loss:.6f}, Val Loss: {epoch_val_loss:.6f}\n")
            f.write(f"AUC-ROC: {auc_roc:.4f}, Precision: {precision:.4f}, Recall: {recall:.4f}, F1-Score: {f1:.4f}\n")
            f.write(f"Learning Rate: {current_lr:.6f}, KLD Weight: {kld_weight:.4f}\n")
            f.write(f"Epoch duration: {epoch_duration:.2f}s, Estimated remaining: {est_remain:.1f} min\n")
            f.write("-" * 60 + "\n")

        with open(log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch,
                f"{epoch_train_loss:.6f}",
                f"{epoch_val_loss:.6f}",
                f"{auc_roc:.4f}",
                f"{precision:.4f}",
                f"{recall:.4f}",
                f"{f1:.4f}",
                f"{current_lr:.6f}",
                f"{kld_weight:.4f}",
                train_samples,
                val_samples,
                BATCH_SIZE
            ])

        # Save checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'disc_optimizer_state_dict': opt_disc.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'history': history,
            'best_auc_roc': best_auc_roc,
        }, f"checkpoint_{epoch}.pt")
        print(f"→ Checkpoint saved at epoch {epoch}")

    if best_model_wts:
        model.load_state_dict(best_model_wts)
        torch.save(best_model_wts, "best_model.pt")
        print("Best model saved to best_model.pt")

    print("Training complete.")
else:
    print("Model or SCALER not initialized.")