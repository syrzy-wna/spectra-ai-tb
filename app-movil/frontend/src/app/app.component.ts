import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { RouterModule } from '@angular/router';
import { IonRouterOutlet, IonApp } from '@ionic/angular/standalone';
import { Storage } from '@ionic/storage-angular';

@Component({
  selector: 'app-root',
  templateUrl: 'app.component.html',
  styleUrls: ['app.component.scss'],
  standalone: true,
  imports: [
    CommonModule,
    RouterModule,
    IonRouterOutlet,
    IonApp,
  ],
})
export class AppComponent implements OnInit {
  showSplash = true;
  isFadingOut = false;

  readonly logoKkmUrl = 'https://i.imgur.com/RilrhDJ.png';
  readonly logoPkdknUrl = 'https://i.imgur.com/288XoKY.png';
  readonly logoSpectraUrl = 'https://i.imgur.com/GCCfVRq.png';

  constructor(private storage: Storage) {
    this.initializeApp();
  }

  ngOnInit(): void {
    const alreadySeen = sessionStorage.getItem('spectra_splash_seen') === '1';
    if (alreadySeen) {
      this.showSplash = false;
      window.dispatchEvent(new CustomEvent('spectra:splash-dismissed'));
      return;
    }
    setTimeout(() => {
      this.dismissSplash();
    }, 1800);
  }

  async initializeApp(): Promise<void> {
    await this.storage.create();
  }

  dismissSplash(): void {
    if (!this.showSplash || this.isFadingOut) return;
    sessionStorage.setItem('spectra_splash_seen', '1');
    this.isFadingOut = true;
    setTimeout(() => {
      this.showSplash = false;
      window.dispatchEvent(new CustomEvent('spectra:splash-dismissed'));
    }, 350);
  }

  onLogoError(event: Event, fallbackUrl: string): void {
    const img = event.target as HTMLImageElement;
    if (img && img.src !== fallbackUrl) {
      img.referrerPolicy = 'no-referrer';
      img.src = fallbackUrl;
    }
  }
}
