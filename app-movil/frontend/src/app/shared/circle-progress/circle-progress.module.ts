import { NgModule } from '@angular/core';
import { CommonModule } from '@angular/common';
import { NgCircleProgressModule } from 'ng-circle-progress';

@NgModule({
  imports: [
    CommonModule,
    NgCircleProgressModule.forRoot({
      radius: 48,
      space: -8,
      outerStrokeWidth: 8,
      innerStrokeWidth: 8,
      innerStrokeColor: '#e2e8f0',
      outerStrokeLinecap: 'round',
      titleColor: '#0f172a',
      titleFontSize: '16',
      titleFontWeight: '800',
      unitsColor: '#475569',
      unitsFontSize: '12',
      unitsFontWeight: '700',
      animation: true,
      animationDuration: 900,
      showUnits: true,
      showSubtitle: false,
      showBackground: false,
      startFromZero: true,
      toFixed: 2,
    }),
  ],
  exports: [NgCircleProgressModule],
})
export class CircleProgressModule {}
